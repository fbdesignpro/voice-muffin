# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M128: the renderer's lexicon stage, its decisions, and decision provenance."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.m18_helpers import M18Case, render_case
from tests.test_hard_replacements_m114 import CARRIED_LITERAL
from tests.test_lexicon_matcher_m127 import FakeProvider, common, entry, lexicon_config
from voice_muffin.lexicon.common_words import WordList
from voice_muffin.lexicon.model import (
    LexiconSnapshot,
    UserReplacementEntry,
    VocabularyEntry,
    lexicon_generation_for,
)
from voice_muffin.lexicon.proposal import (
    LexiconProposal,
    LexiconProposer,
    skipped_proposal,
)
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.recognition.model import RecognitionPositionalCaseCandidate
from voice_muffin.transcription.model import (
    DecisionProvenance,
    LexiconRenderDecision,
    TextInsertionProposal,
    TextPlan,
    TextRenderFailure,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

NO_CONTEXT = LexiconScoringContext()


def kubernetes(**changes: object) -> VocabularyEntry:
    # FakeProvider pronounces one phone per character, so these phones match
    # the heard words exactly.
    value = entry(
        "v_kubernetes",
        "Kubernetes",
        ("cooper netties", "coopernetties"),
        written_phones="kubernetes",
    )
    return replace(value, **changes)  # type: ignore[arg-type]


def literal(value: VocabularyEntry) -> VocabularyEntry:
    return replace(value, capitalization="literal")


def offer_only(value: VocabularyEntry) -> VocabularyEntry:
    return replace(value, auto_replace=False)


def hard(entry_id: str, form: str, written: str, **changes: str) -> UserReplacementEntry:
    return UserReplacementEntry(
        id=entry_id,
        forms=(form,),
        written=written,
        capitalization="literal",
        **changes,  # type: ignore[arg-type]
    )


def lexicon_of(
    *vocabulary: VocabularyEntry,
    replacements: tuple[UserReplacementEntry, ...] = (),
) -> LexiconSnapshot:
    return LexiconSnapshot(
        locale="en-US",
        generation=lexicon_generation_for(
            locale="en-US", vocabulary=vocabulary, replacements=replacements
        ),
        vocabulary=vocabulary,
        replacements=replacements,
    )


def proposer_for(
    snapshot: LexiconSnapshot,
    *,
    common_words: WordList | None = None,
    context: LexiconScoringContext = NO_CONTEXT,
):  # type: ignore[no-untyped-def]
    def build(plan: TextPlan) -> LexiconProposal:
        return LexiconProposer(lexicon_config(), common_words=common_words).propose(
            plan,
            snapshot,
            (context,),
            service=PronunciationService(PhoneticsConfig(), provider=FakeProvider()),
            proposal_id="lexicon:m128",
        )[0]

    return build


def case_of(
    text: str,
    *vocabulary: VocabularyEntry,
    replacements: tuple[UserReplacementEntry, ...] = (),
    common_words: WordList | None = None,
    **kwargs: object,
) -> M18Case:
    snapshot = lexicon_of(*vocabulary, replacements=replacements)
    return render_case(
        text,
        lexicon=snapshot,
        lexicon_proposal=proposer_for(snapshot, common_words=common_words),
        **kwargs,  # type: ignore[arg-type]
    )


def render(text: str, *vocabulary: VocabularyEntry, **kwargs: object) -> TextInsertionProposal:
    result = case_of(text, *vocabulary, **kwargs).result
    assert isinstance(result, TextInsertionProposal), result
    return result


def decision(proposal: TextInsertionProposal, entry_id: str) -> LexiconRenderDecision:
    # Neighbouring spans ("to cooper netties") score below the offer threshold
    # and are kept only as diagnostics; every test here targets the other one.
    selected = [
        value
        for value in proposal.lexicon_decisions
        if value.entry_id == entry_id and value.disposition != "below_offer"
    ]
    assert len(selected) == 1, proposal.lexicon_decisions
    return selected[0]


def provenance(
    proposal: TextInsertionProposal, entry_id: str
) -> DecisionProvenance:
    selected = [value for value in proposal.decision_provenance if value.entry_id == entry_id]
    assert len(selected) == 1, proposal.decision_provenance
    return selected[0]


def lexicon_transforms(proposal: TextInsertionProposal) -> list[tuple[str, str | None]]:
    return [
        (value.transform, value.target_kind)
        for value in proposal.applied_transforms
        if value.target_kind == "lexicon"
    ]


# ---------------------------------------------------------------------------
# Applying and skipping
# ---------------------------------------------------------------------------


def test_a_proposed_candidate_is_applied_with_exact_evidence() -> None:
    proposal = render("deploy it to cooper netties", kubernetes())

    assert proposal.rendered_text == "Deploy it to Kubernetes"
    applied = decision(proposal, "v_kubernetes")
    assert applied.disposition == "applied"
    assert (applied.heard, applied.written) == ("cooper netties", "Kubernetes")
    assert applied.source_span == (13, 27)
    assert applied.final_span == (13, 23)
    assert applied.expected_visible == "Kubernetes"
    assert applied.matched_source == "sounds_like"
    assert applied.matched_spelling == "cooper netties"
    assert lexicon_transforms(proposal) == [("lexicon", "lexicon")]
    record = provenance(proposal, "v_kubernetes")
    assert record.decision_id == applied.decision_id
    assert (record.stage, record.outcome) == ("lexicon", "substituted")
    assert (record.stage_input_text, record.stage_output_text) == (
        "cooper netties",
        "Kubernetes",
    )
    assert record.stage_span == record.source_span == (13, 27)
    assert (record.final_span, record.final_text) == ((13, 23), "Kubernetes")


def test_a_skipped_proposal_renders_exactly_like_no_proposal() -> None:
    plain = render_case("deploy it to cooper netties").result

    def skipped(plan: TextPlan) -> LexiconProposal:
        return skipped_proposal(
            "deadline_exceeded",
            proposal_id="lexicon:m128",
            intrinsic_text=plan.intrinsic_text,
            scoring_context=NO_CONTEXT,
        )

    result = render_case("deploy it to cooper netties", lexicon_proposal=skipped).result

    assert isinstance(result, TextInsertionProposal)
    assert result == plain
    assert result.lexicon_decisions == () and result.decision_provenance == ()


def test_a_proposal_for_another_plan_is_an_internal_transform_error() -> None:
    other = render_case("something else entirely").plan
    snapshot = lexicon_of(kubernetes())

    result = render_case(
        "deploy it to cooper netties",
        lexicon=snapshot,
        lexicon_proposal=proposer_for(snapshot)(other),
    ).result

    assert isinstance(result, TextRenderFailure)
    assert (result.code, result.details_code) == (
        "internal_transform_error",
        "intrinsic_transform_failed",
    )


# ---------------------------------------------------------------------------
# Exact beats phonetic (pipeline step 3)
# ---------------------------------------------------------------------------


def test_a_selected_number_vetoes_an_overlapping_candidate() -> None:
    twenty_five = entry("v_xxv", "XXV", ("twenty five", "twentyfive"))

    proposal = render("take twenty five", twenty_five)

    assert proposal.rendered_text == "Take 25"
    vetoed = decision(proposal, "v_xxv")
    assert (vetoed.disposition, vetoed.vetoed_by) == ("vetoed", "number")
    assert vetoed.final_span is None and vetoed.decision_id is None
    assert proposal.decision_provenance == ()


def test_spoken_punctuation_vetoes_an_overlapping_candidate() -> None:
    komma = entry("v_komma", "Komma", ("comma", "comma"))

    proposal = render("a comma b", komma)

    assert proposal.rendered_text == "A, b"
    vetoed = decision(proposal, "v_komma")
    assert (vetoed.disposition, vetoed.vetoed_by) == ("vetoed", "punctuation")


@pytest.mark.parametrize(
    ("text", "kwargs"),
    [
        ("cooper netties", {"directive_ids": ("literal_next",)}),
        ("cooper netties", {"before_state": CARRIED_LITERAL}),
        ("say literal cooper netties", {}),
    ],
    ids=["leading", "carried", "inline"],
)
def test_each_literal_source_vetoes_the_candidate_it_owns(
    text: str,
    kwargs: dict[str, object],
) -> None:
    proposal = render(text, kubernetes(), **kwargs)

    assert "cooper netties" in proposal.rendered_text.lower()
    vetoed = decision(proposal, "v_kubernetes")
    assert (vetoed.disposition, vetoed.vetoed_by) == ("vetoed", "literal")
    assert lexicon_transforms(proposal) == [("literal_veto", "lexicon")]
    assert "next_literal" in proposal.one_shot_slots_to_consume_on_success


# ---------------------------------------------------------------------------
# Hard replacements see lexicon output (settled decision 5)
# ---------------------------------------------------------------------------


def test_phonetic_output_feeds_a_hard_replacement() -> None:
    proposal = render(
        "deploy cooper netties cluster now",
        kubernetes(),
        replacements=(hard("ur_k8s", "kubernetes cluster", "K8s"),),
    )

    assert proposal.rendered_text == "Deploy K8s now"
    lexicon = provenance(proposal, "v_kubernetes")
    replacement = provenance(proposal, "ur_k8s")
    # The hard match covers the whole lexicon output plus a neighbouring word.
    assert lexicon.consumed_by == (replacement.decision_id,)
    assert lexicon.consumption == "full"
    assert replacement.stage_input_text == "Kubernetes cluster"
    source = "deploy cooper netties cluster now"
    assert source[slice(*replacement.source_span)] == "cooper netties cluster"
    # A consumed decision forward-maps onto its consumer's enclosing output.
    assert lexicon.final_text == "K8s"


def test_the_new_york_city_cascade_reports_exact_sources() -> None:
    new_york = entry("v_ny", "NY", ("new york", "newyork"))

    proposal = render(
        "new york city period",
        new_york,
        replacements=(hard("ur_nyc", "ny city", "NYC"),),
    )

    assert proposal.rendered_text == "NYC."
    lexicon = provenance(proposal, "v_ny")
    replacement = provenance(proposal, "ur_nyc")
    assert (lexicon.stage_input_text, lexicon.stage_output_text) == ("new york", "NY")
    assert (replacement.stage_input_text, replacement.stage_output_text) == ("NY city", "NYC")
    assert replacement.stage_span == (0, 7)
    # The period joins left and deletes the space exactly at the end of the
    # hard match; the source span must not claim it.
    assert "new york city period"[slice(*replacement.source_span)] == "new york city"
    assert lexicon.consumption == "full"
    assert lexicon.consumed_by == (replacement.decision_id,)


def test_partial_consumption_of_a_lexicon_output() -> None:
    newark = entry("v_new_york", "New York", ("newark", "newark"))

    proposal = render("newark", newark, replacements=(hard("ur_ny", "new", "NY"),))

    assert proposal.rendered_text == "NY York"
    assert provenance(proposal, "v_new_york").consumption == "partial"


def test_branching_consumption_of_a_lexicon_output() -> None:
    newark = entry("v_new_york", "New York", ("newark", "newark"))

    proposal = render(
        "newark",
        newark,
        replacements=(hard("ur_ny", "new", "NY"), hard("ur_yk", "york", "YK")),
    )

    assert proposal.rendered_text == "NY YK"
    lexicon = provenance(proposal, "v_new_york")
    assert lexicon.consumption == "branching"
    assert set(lexicon.consumed_by) == {
        provenance(proposal, "ur_ny").decision_id,
        provenance(proposal, "ur_yk").decision_id,
    }


def test_a_join_trim_inside_a_hard_match_belongs_to_its_source() -> None:
    hash_sign = replace(entry("v_hash", "#", ("hash", "hash")), join_right="join")

    proposal = render(
        "hash tag please",
        hash_sign,
        replacements=(hard("ur_hashtag", "#tag", "Hashtag"),),
    )

    assert proposal.rendered_text == "Hashtag please"
    replacement = provenance(proposal, "ur_hashtag")
    # The deletion the joining output made lies strictly inside the match.
    assert "hash tag please"[slice(*replacement.source_span)] == "hash tag"


def test_a_later_hard_occurrence_keeps_an_exact_source_after_length_changes() -> None:
    proposal = render("cooper netties et cetera and three d", kubernetes())

    assert proposal.rendered_text == "Kubernetes etc. and 3D"
    three_d = next(
        value
        for value in proposal.decision_provenance
        if value.stage_input_text == "three d"
    )
    source = "cooper netties et cetera and three d"
    assert source[slice(*three_d.source_span)] == "three d"
    assert three_d.stage_input_text == "three d"


def test_decision_ids_are_stable_across_renders_of_one_basis() -> None:
    first = render("new york city period", entry("v_ny", "NY", ("new york", "newyork")),
                   replacements=(hard("ur_nyc", "ny city", "NYC"),))
    second = render("new york city period", entry("v_ny", "NY", ("new york", "newyork")),
                    replacements=(hard("ur_nyc", "ny city", "NYC"),))

    assert [value.decision_id for value in first.decision_provenance] == [
        value.decision_id for value in second.decision_provenance
    ]
    assert len({value.decision_id for value in first.decision_provenance}) == 2


def test_a_sharp_s_expansion_before_a_decision_keeps_its_final_span() -> None:
    proposal = render(
        "straße cooper netties", literal(kubernetes()), directive_ids=("all_caps_on",)
    )

    assert proposal.rendered_text == "STRASSE Kubernetes"
    record = provenance(proposal, "v_kubernetes")
    assert proposal.rendered_text[slice(*record.final_span)] == record.final_text
    assert record.final_text == "Kubernetes"


# ---------------------------------------------------------------------------
# Literal capitalization through the four casing paths
# ---------------------------------------------------------------------------

IPHONE = literal(entry("v_iphone", "iPhone", ("eye phone", "eyephone")))


@pytest.mark.parametrize(
    ("text", "kwargs", "rendered"),
    [
        # Outer sentence capitalization at a document start.
        ("eye phone rocks", {"insertion_policy_default": "smart"}, "iPhone rocks"),
        # Sentence capitalization after spoken terminal punctuation.
        (
            "done period eye phone rocks",
            {"insertion_policy_default": "smart"},
            "Done. iPhone rocks",
        ),
        # A next-token one-shot is satisfied, unchanged, at the protected target.
        (
            "eye phone rocks",
            {"insertion_policy_default": "smart", "directive_ids": ("all_caps_next",)},
            "iPhone rocks",
        ),
        # Persistent casing runs piecewise around the protected output.
        ("eye phone rocks", {"directive_ids": ("initial_caps_on",)}, "iPhone Rocks"),
        ("eye phone rocks", {"directive_ids": ("all_caps_on",)}, "iPhone ROCKS"),
    ],
    ids=[
        "outer_sentence",
        "intra_sentence",
        "next_token",
        "persistent_initial",
        "persistent_upper",
    ],
)
def test_a_literal_output_keeps_its_casing(
    text: str,
    kwargs: dict[str, object],
    rendered: str,
) -> None:
    proposal = render(text, IPHONE, **kwargs)

    assert proposal.rendered_text == rendered
    assert decision(proposal, "v_iphone").expected_visible == "iPhone"


def test_a_normal_output_takes_every_casing_stage() -> None:
    proposal = render("eye phone rocks", replace(IPHONE, capitalization="normal"),
                      directive_ids=("all_caps_on",))

    assert proposal.rendered_text == "IPHONE ROCKS"


def test_a_next_token_one_shot_aimed_at_a_literal_output_is_consumed() -> None:
    proposal = render(
        "eye phone rocks",
        IPHONE,
        insertion_policy_default="smart",
        directive_ids=("all_caps_next",),
    )

    assert "next_token_capitalization" in proposal.one_shot_slots_to_consume_on_success


# ---------------------------------------------------------------------------
# Spelling-identical candidates
# ---------------------------------------------------------------------------


def test_a_correct_policy_entry_is_skipped_but_still_protects() -> None:
    proposal = render(
        "deploy Kubernetes", literal(kubernetes()), directive_ids=("no_caps_on",)
    )

    assert proposal.rendered_text == "deploy Kubernetes"
    applied = decision(proposal, "v_kubernetes")
    assert applied.no_op and applied.disposition == "applied"
    # Nothing ran, so no transform, but the decision still has provenance.
    assert lexicon_transforms(proposal) == []
    assert provenance(proposal, "v_kubernetes").outcome == "unchanged"


def test_a_correct_joining_entry_fuses_at_an_internal_position() -> None:
    proposal = render("deploy Kubernetes cluster", kubernetes(join_right="join"))

    assert proposal.rendered_text == "Deploy Kubernetescluster"
    assert lexicon_transforms(proposal) == [("lexicon", "lexicon")]
    assert not next(
        value for value in proposal.applied_transforms if value.transform == "lexicon"
    ).changed


def test_a_correct_joining_entry_closes_a_directive_segment_gap() -> None:
    proposal = render("deploy Kubernetes cap cluster", kubernetes(join_right="join"))

    assert proposal.rendered_text == "Deploy KubernetesCluster"


def test_a_correct_joining_entry_exports_its_join_at_the_payload_edge() -> None:
    joined = render(
        "deploy Kubernetes",
        kubernetes(join_right="join"),
        app="code",
        insertion_policy_default="smart",
        right_text=" y",
        right_edge="contiguous",
    )
    plain = render(
        "deploy Kubernetes",
        kubernetes(),
        app="code",
        insertion_policy_default="smart",
        right_text=" y",
        right_edge="contiguous",
    )

    expected = "lexicon:vocabulary:v_kubernetes:join_right"
    assert joined.space_adjustment.right.status == "planned"
    assert joined.space_adjustment.right.provenance == expected
    # Policy joins name no origin, so an ordinary edge reads as before.
    assert plain.space_adjustment.right.provenance != expected


def test_whisper_positional_case_mid_sentence_and_at_a_sentence_start() -> None:
    willow = literal(entry("v_willow", "Willow", written_phones="willow"))
    positional = RecognitionPositionalCaseCandidate(0, "Willow", "willow")

    middle = render(
        "Willow grows",
        willow,
        positional_case_candidate=positional,
        left_text="ordinary text",
        left_edge="contiguous",
        insertion_policy_default="smart",
    )
    start = render(
        "Willow grows",
        willow,
        positional_case_candidate=positional,
        insertion_policy_default="smart",
    )

    # Mid-sentence the stage sees the normalized "willow": merely protecting
    # the range would freeze the wrong spelling, so it is a real replacement.
    in_middle = decision(middle, "v_willow")
    assert middle.rendered_text.strip() == "Willow grows"
    assert (in_middle.heard, in_middle.stage_input_text, in_middle.no_op) == (
        "Willow",
        "willow",
        True,
    )
    assert [
        value.changed
        for value in middle.applied_transforms
        if value.transform == "lexicon"
    ] == [True]
    # At a sentence start nothing was normalized, so the candidate is skipped
    # and its literal capitalization protects the span.
    at_start = decision(start, "v_willow")
    assert start.rendered_text == "Willow grows"
    assert at_start.stage_input_text == "Willow"
    assert lexicon_transforms(start) == []


# ---------------------------------------------------------------------------
# Near-misses: recognition text versus document text
# ---------------------------------------------------------------------------

WRIGHT = entry("v_wright", "Wright", written_phones="write")


def test_a_sentence_initial_near_miss_keeps_heard_and_visible_apart() -> None:
    proposal = render(
        "write it down",
        WRIGHT,
        common_words=common("write"),
        insertion_policy_default="smart",
    )

    assert proposal.rendered_text == "Write it down"
    near = decision(proposal, "v_wright")
    assert near.disposition == "common_word_guard"
    assert near.is_offered
    assert near.heard == "write"
    assert near.expected_visible == "Write"
    assert near.final_span == (0, 5)
    assert near.decision_id is None


def test_a_near_miss_after_a_sharp_s_expansion_keeps_an_exact_span() -> None:
    proposal = render(
        "straße write",
        WRIGHT,
        common_words=common("write"),
        directive_ids=("all_caps_on",),
    )

    assert proposal.rendered_text == "STRASSE WRITE"
    near = decision(proposal, "v_wright")
    assert near.final_span == (8, 13)
    assert near.expected_visible == "WRITE"


@pytest.mark.parametrize(
    ("text", "vocabulary", "replacements", "entry_id"),
    [
        (
            "take twenty five",
            (offer_only(entry("v_xxv", "XXV", ("twenty five", "twentyfive"))),),
            (),
            "v_xxv",
        ),
        (
            "a comma b",
            (offer_only(entry("v_komma", "Komma", ("comma", "comma"))),),
            (),
            "v_komma",
        ),
        (
            "deploy cooper netties",
            (kubernetes(), offer_only(entry("v_cooper", "Kuper", ("cooper", "cooper")))),
            (),
            "v_cooper",
        ),
        (
            "and et cetera",
            (offer_only(entry("v_etc", "Etcetera", ("et cetera", "etcetera"))),),
            (),
            "v_etc",
        ),
    ],
    ids=["number", "punctuation", "lexicon", "hard_replacement"],
)
def test_a_near_miss_overlapping_a_length_changing_replacement_is_not_rebasable(
    text: str,
    vocabulary: tuple[VocabularyEntry, ...],
    replacements: tuple[UserReplacementEntry, ...],
    entry_id: str,
) -> None:
    proposal = render(text, *vocabulary, replacements=replacements)

    near = decision(proposal, entry_id)
    assert near.disposition == "near_miss_not_rebasable"
    assert near.final_span is None and not near.is_offered
    # The recognition evidence is kept for diagnostics.
    assert near.candidate.disposition == "offer_only_entry"


# ---------------------------------------------------------------------------
# Consumed directive origins
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kwargs", "origin"),
    [
        # A lexical one-shot: literal escapes its token.
        ("cooper netties", {"directive_ids": ("literal_next",)}, "literal_next"),
        # An inline no-space closing a directive segment gap.
        ("alpha no space beta", {}, "no_space"),
        # A next-token casing one-shot.
        ("alpha cap beta", {}, "initial_cap_next"),
        # The outer no-space suppression, consumed after segment assembly.
        (
            "alpha",
            {
                "directive_ids": ("no_space",),
                "insertion_policy_default": "smart",
                "left_text": "x",
                "left_edge": "contiguous",
            },
            "no_space",
        ),
    ],
    ids=["lexical_one_shot", "inline_no_space", "next_token_casing", "outer_no_space"],
)
def test_every_consumed_directive_origin_is_exposed(
    text: str,
    kwargs: dict[str, object],
    origin: str,
) -> None:
    proposal = render(text, kubernetes(), **kwargs)

    assert origin in {value.origin_id for value in proposal.consumed_origins}


# ---------------------------------------------------------------------------
# Value validation
# ---------------------------------------------------------------------------


def test_lexicon_decision_and_provenance_validation() -> None:
    proposal = render("deploy it to cooper netties", kubernetes())
    applied = decision(proposal, "v_kubernetes")
    record = provenance(proposal, "v_kubernetes")

    with pytest.raises(ValueError, match="vetoed"):
        replace(applied, vetoed_by="number")
    with pytest.raises(ValueError, match="decision id"):
        replace(applied, decision_id=None)
    with pytest.raises(ValueError, match="stage input"):
        replace(applied, stage_input_text="cooper nettiez")
    with pytest.raises(ValueError, match="does not select"):
        replace(applied, expected_visible="Kube")
    with pytest.raises(ValueError, match="consumption"):
        replace(record, consumption="full")
    with pytest.raises(ValueError, match="form"):
        replace(record, form="cooper netties")
    with pytest.raises(ValueError, match="unique"):
        replace(proposal, decision_provenance=(record, record))
