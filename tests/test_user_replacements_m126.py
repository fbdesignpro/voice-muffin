# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M126: the user hard-replacement layer, shadowing, and active join metadata."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.m18_helpers import render_case
from tests.test_execution_observation_m17 import rich_backend
from tests.test_mixed_programs import config as session_config
from tests.test_mixed_programs import process
from voice_muffin.context.directive_state import (
    AppliedDirectiveStateOrigin,
    BuiltInDirectiveStateOrigin,
    DirectiveState,
)
from voice_muffin.core.config import AppConfig
from voice_muffin.lexicon.model import (
    LexiconSnapshot,
    UserReplacementEntry,
    lexicon_generation_for,
)
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.runtime.session import CommandSession
from voice_muffin.transcription.model import TextInsertionProposal
from voice_muffin.transcription.replacements import (
    ReplacementEntry,
    effective_replacement_catalog,
    load_default_replacement_catalog,
    replacement_catalog_from_data,
)

CARRIED_LITERAL = DirectiveState(
    literal_next=True,
    provenance=(
        BuiltInDirectiveStateOrigin(),
        AppliedDirectiveStateOrigin(
            directive_id="literal_next",
            utterance_id="previous",
            program_id="previous:program",
            original_step_index=0,
            transition_kind="set_literal_next",
            axis="literals",
            state_slot="next_literal",
            active_value=True,
        ),
    ),
)


def shipped(**entries: dict[str, object]):  # type: ignore[no-untyped-def]
    return replacement_catalog_from_data(
        {
            "schema_version": 1,
            "locale": "en-US",
            "category": {"id": "test", "label": "Test"},
            "replacements": entries,
        }
    )


def user(*entries: UserReplacementEntry, locale: str = "en-US") -> LexiconSnapshot:
    """A snapshot carrying only a user replacement layer, as a render input."""

    return LexiconSnapshot(
        locale=locale,
        generation=lexicon_generation_for(
            locale=locale,
            vocabulary=(),
            replacements=entries,
        ),
        replacements=entries,
    )


def entry(
    entry_id: str,
    *forms: str,
    written: str,
    capitalization: str = "normal",
    join_left: str = "policy",
    join_right: str = "policy",
) -> UserReplacementEntry:
    return UserReplacementEntry(
        id=entry_id,
        forms=forms,
        written=written,
        capitalization=capitalization,  # type: ignore[arg-type]
        join_left=join_left,  # type: ignore[arg-type]
        join_right=join_right,  # type: ignore[arg-type]
    )


def render(
    text: str,
    *,
    lexicon: LexiconSnapshot | None = None,
    replacements=None,  # type: ignore[no-untyped-def]
    directives: tuple[str, ...] = (),
    policy: str = "exact",
    before_state: DirectiveState | None = None,
    left_text: str = "",
    left_edge: str = "document_edge",
    right_text: str = "",
    right_edge: str = "document_edge",
) -> TextInsertionProposal:
    result = render_case(
        text,
        app="code",
        insertion_policy_default=policy,  # type: ignore[arg-type]
        replacement_catalog=replacements,
        lexicon=lexicon,
        directive_ids=directives,
        before_state=before_state,
        left_text=left_text,
        left_edge=left_edge,  # type: ignore[arg-type]
        right_text=right_text,
        right_edge=right_edge,  # type: ignore[arg-type]
    ).result
    assert isinstance(result, TextInsertionProposal), result
    return result


def decision(proposal: TextInsertionProposal, entry_id: str):  # type: ignore[no-untyped-def]
    selected = [
        value
        for value in proposal.replacement_decisions
        if value.entry_id == entry_id
    ]
    assert len(selected) == 1, proposal.replacement_decisions
    return selected[0]


def origins(proposal: TextInsertionProposal) -> list[str]:
    return [
        transform.origin_id
        for transform in proposal.applied_transforms
        if transform.transform == "hard_replacement"
    ]


# ---------------------------------------------------------------------------
# Shadowing
# ---------------------------------------------------------------------------


def test_a_user_form_shadows_the_case_folded_shipped_form() -> None:
    catalog = shipped(
        etc={"forms": ["et cetera", "etcetera"], "written": "etc.", "capitalization": "normal"}
    )
    effective = effective_replacement_catalog(
        catalog,
        (entry("ur_etc", "Et Cetera", written="et al."),),
    )

    assert [
        (value.form, value.shipped_entry_id, value.user_entry_id)
        for value in effective.shadowed
    ] == [("et cetera", "etc", "ur_etc")]


def test_a_shadowed_entry_keeps_every_form_the_user_did_not_claim() -> None:
    catalog = shipped(
        etc={"forms": ["et cetera", "etcetera"], "written": "etc.", "capitalization": "normal"}
    )
    proposal = render(
        "et cetera and etcetera",
        replacements=catalog,
        lexicon=user(entry("ur_etc", "et cetera", written="et al.")),
    )

    assert proposal.rendered_text == "et al. and etc."
    assert [(value.layer, value.entry_id) for value in proposal.replacement_decisions] == [
        ("user", "ur_etc"),
        ("shipped", "etc"),
    ]


def test_an_entry_whose_every_form_is_shadowed_stops_matching() -> None:
    catalog = shipped(
        etc={"forms": ["et cetera"], "written": "etc.", "capitalization": "normal"}
    )
    proposal = render(
        "et cetera",
        replacements=catalog,
        lexicon=user(entry("ur_etc", "et cetera", written="et al.")),
    )

    assert proposal.rendered_text == "et al."
    assert [value.layer for value in proposal.replacement_decisions] == ["user"]


def test_shadowing_is_case_folded_and_whitespace_normalized() -> None:
    catalog = shipped(
        etc={"forms": ["et   cetera"], "written": "etc.", "capitalization": "normal"}
    )
    effective = effective_replacement_catalog(
        catalog,
        (entry("ur_etc", "ET CETERA", written="et al."),),
    )

    assert len(effective.shadowed) == 1


def test_a_collision_inside_the_user_layer_is_still_an_error() -> None:
    catalog = load_default_replacement_catalog()

    with pytest.raises(ValueError, match="user replacement form is ambiguous"):
        effective_replacement_catalog(
            catalog,
            (
                entry("ur_one", "voice muffin", written="Voice Muffin"),
                entry("ur_two", "Voice Muffin", written="VM"),
            ),
        )


def test_an_untouched_shipped_catalog_reports_no_shadowing() -> None:
    catalog = load_default_replacement_catalog()
    effective = effective_replacement_catalog(catalog)

    assert effective.shadowed == ()
    # The no-user-layer path must reuse the catalog's own index, so an untouched
    # render never pays for composition.
    assert effective is catalog.effective


def test_a_user_entry_may_reuse_a_shipped_id() -> None:
    catalog = shipped(
        three_d={"forms": ["three d"], "written": "3D", "capitalization": "literal"}
    )
    proposal = render(
        "three d and tri d",
        replacements=catalog,
        lexicon=user(entry("three_d", "tri d", written="3-D")),
    )

    assert proposal.rendered_text == "3D and 3-D"
    assert sorted(
        (value.layer, value.entry_id, value.rendered_text)
        for value in proposal.replacement_decisions
    ) == [("shipped", "three_d", "3D"), ("user", "three_d", "3-D")]
    assert origins(proposal) == [
        "replacement:three_d",
        "replacement:user:three_d",
    ]


# ---------------------------------------------------------------------------
# Layer evidence
# ---------------------------------------------------------------------------


def test_one_utterance_reports_both_layers() -> None:
    proposal = render(
        "voice muffin et cetera three d",
        lexicon=user(entry("ur_vm", "voice muffin", written="Voice Muffin")),
    )

    assert proposal.rendered_text == "Voice Muffin etc. 3D"
    assert [(value.layer, value.entry_id) for value in proposal.replacement_decisions] == [
        ("user", "ur_vm"),
        ("shipped", "et_cetera"),
        ("shipped", "three_d"),
    ]
    assert origins(proposal) == [
        "replacement:user:ur_vm",
        "replacement:et_cetera",
        "replacement:three_d",
    ]


def test_leftmost_longest_selection_spans_both_layers() -> None:
    catalog = shipped(
        short={"forms": ["alpha"], "written": "A", "capitalization": "normal"}
    )
    proposal = render(
        "alpha beta",
        replacements=catalog,
        lexicon=user(entry("ur_long", "alpha beta", written="AB")),
    )

    # The user's two-token form is longer at the same position, so it wins over
    # the shipped one-token form without either layer being preferred by rank.
    assert proposal.rendered_text == "AB"
    assert [value.layer for value in proposal.replacement_decisions] == ["user"]


def test_a_user_form_may_match_built_in_number_output() -> None:
    proposal = render(
        "twenty five d",
        lexicon=user(entry("ur_25d", "25 d", written="25D", capitalization="literal")),
    )

    assert proposal.rendered_text == "25D"
    assert decision(proposal, "ur_25d").matched_text == "25 d"


def test_user_output_is_never_rescanned() -> None:
    proposal = render(
        "alpha",
        lexicon=user(
            entry("ur_a", "alpha", written="beta"),
            entry("ur_b", "beta", written="gamma"),
        ),
    )

    assert proposal.rendered_text == "beta"
    assert [value.entry_id for value in proposal.replacement_decisions] == ["ur_a"]


# ---------------------------------------------------------------------------
# Join metadata, both layers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("join_left", "join_right", "rendered"),
    [
        ("policy", "policy", "a - b"),
        ("join", "policy", "a- b"),
        ("policy", "join", "a -b"),
        ("join", "join", "a-b"),
    ],
)
def test_each_join_combination_trims_only_its_own_side(
    join_left: str,
    join_right: str,
    rendered: str,
) -> None:
    proposal = render(
        "a dash b",
        lexicon=user(
            entry(
                "ur_dash",
                "dash",
                written="-",
                capitalization="literal",
                join_left=join_left,
                join_right=join_right,
            )
        ),
    )

    assert proposal.rendered_text == rendered


def test_a_joined_span_still_selects_its_rendered_text() -> None:
    proposal = render(
        "a dash b",
        lexicon=user(
            entry(
                "ur_dash",
                "dash",
                written="-",
                capitalization="literal",
                join_left="join",
                join_right="join",
            )
        ),
    )
    value = decision(proposal, "ur_dash")

    assert proposal.rendered_text == "a-b"
    assert (value.character_start, value.character_end) == (1, 2)
    assert value.rendered_text == "-"


def test_two_adjacent_joining_replacements_collapse_one_gap() -> None:
    proposal = render(
        "open close",
        lexicon=user(
            entry("ur_open", "open", written="(", capitalization="literal", join_right="join"),
            entry("ur_close", "close", written=")", capitalization="literal", join_left="join"),
        ),
    )

    assert proposal.rendered_text == "()"


def test_a_shipped_entry_joins_exactly_like_a_user_one() -> None:
    catalog = shipped(
        dash={
            "forms": ["dash"],
            "written": "-",
            "capitalization": "literal",
            "join_left": "join",
            "join_right": "join",
        }
    )

    assert render("a dash b", replacements=catalog).rendered_text == "a-b"


def test_a_join_beside_spoken_punctuation_output_keeps_the_barrier() -> None:
    proposal = render(
        "a dash comma b",
        lexicon=user(
            entry(
                "ur_dash",
                "dash",
                written="-",
                capitalization="literal",
                join_left="join",
                join_right="join",
            )
        ),
    )

    # The comma's own output is a match barrier and keeps its own join rules;
    # the replacement's join_right may only close the gap up to it.
    assert proposal.rendered_text == "a-, b"


@pytest.mark.parametrize(
    ("side", "payload", "join_side"),
    [("left", "dash b", "join_left"), ("right", "a dash", "join_right")],
)
def test_an_edge_join_reaches_the_boundary_layer(
    side: str,
    payload: str,
    join_side: str,
) -> None:
    context = (
        {"left_text": "x ", "left_edge": "contiguous"}
        if side == "left"
        else {"right_text": " y", "right_edge": "contiguous"}
    )
    joined = render(
        payload,
        policy="smart",
        lexicon=user(
            entry(
                "ur_dash",
                "dash",
                written="-",
                capitalization="literal",
                **{join_side: "join"},
            )
        ),
        **context,  # type: ignore[arg-type]
    )
    plain = render(
        payload,
        policy="smart",
        lexicon=user(entry("ur_dash", "dash", written="-", capitalization="literal")),
        **context,  # type: ignore[arg-type]
    )

    # A replacement that owns a payload edge exports its join the way spoken
    # punctuation does, so the boundary layer removes the document's own space.
    expected = f"replacement:user:ur_dash:{join_side}"
    assert getattr(joined.space_adjustment, side).status == "planned"
    assert getattr(joined.space_adjustment, side).provenance == expected
    assert getattr(plain.space_adjustment, side).provenance != expected


def test_a_leading_join_suppresses_the_inline_directive_separator() -> None:
    joined = render(
        "say cap dash now",
        lexicon=user(
            entry(
                "ur_dash",
                "dash",
                written="-",
                capitalization="literal",
                join_left="join",
            )
        ),
    )
    plain = render(
        "say cap dash now",
        lexicon=user(entry("ur_dash", "dash", written="-", capitalization="literal")),
    )

    # The inline directive splits the payload, but a leading join still closes
    # the segment gap, exactly as spoken punctuation does. The written target
    # holds no cased character, so "cap" carries past it to the next word.
    assert joined.rendered_text == "say- Now"
    assert plain.rendered_text == "say - Now"


def test_policy_joins_leave_the_shipped_render_unchanged() -> None:
    # The merge gate: every shipped entry is authored with the default "policy",
    # so activating join metadata must not move a single character.
    without = render("say et cetera now three d", policy="smart")
    with_empty_layer = render(
        "say et cetera now three d",
        policy="smart",
        lexicon=user(),
    )

    assert without.rendered_text == with_empty_layer.rendered_text
    assert without.applied_transforms == with_empty_layer.applied_transforms
    assert without.replacement_decisions == with_empty_layer.replacement_decisions
    assert without.space_adjustment == with_empty_layer.space_adjustment
    assert all(
        value.layer == "shipped" for value in without.replacement_decisions
    )


# ---------------------------------------------------------------------------
# M114 barriers and ownership, re-run against user entries
# ---------------------------------------------------------------------------


def test_a_literal_directive_vetoes_a_user_match() -> None:
    proposal = render(
        "voice muffin",
        directives=("literal_next",),
        lexicon=user(entry("ur_vm", "voice muffin", written="Voice Muffin")),
    )

    assert proposal.rendered_text == "voice muffin"
    assert decision(proposal, "ur_vm").outcome == "vetoed_by_literal"
    assert decision(proposal, "ur_vm").layer == "user"


def test_a_vetoed_user_form_never_falls_back_to_a_shorter_one() -> None:
    proposal = render(
        "alpha beta",
        directives=("literal_next",),
        lexicon=user(
            entry("ur_long", "alpha beta", written="AB"),
            entry("ur_short", "beta", written="B"),
        ),
    )

    assert proposal.rendered_text == "alpha beta"
    assert [value.entry_id for value in proposal.replacement_decisions] == ["ur_long"]


def test_a_dictated_line_break_bars_a_user_match() -> None:
    proposal = render(
        "alpha new line beta",
        lexicon=user(entry("ur_ab", "alpha beta", written="AB")),
    )

    assert proposal.rendered_text == "alpha\nbeta"
    assert proposal.replacement_decisions == ()


def test_spoken_punctuation_output_bars_a_user_match() -> None:
    proposal = render(
        "example dot com",
        lexicon=user(entry("ur_site", "example . com", written="EXAMPLE.COM")),
    )

    assert proposal.rendered_text == "example.com"
    assert proposal.replacement_decisions == ()


def test_a_directive_segment_bars_a_user_match() -> None:
    proposal = render(
        "alpha cap beta",
        lexicon=user(entry("ur_ab", "alpha beta", written="AB")),
    )

    assert proposal.rendered_text == "alpha Beta"
    assert proposal.replacement_decisions == ()


def test_a_literal_user_target_resists_persistent_casing() -> None:
    proposal = render(
        "say voice muffin now",
        directives=("all_caps_on",),
        lexicon=user(
            entry("ur_vm", "voice muffin", written="VoiceMuffin", capitalization="literal")
        ),
    )

    assert proposal.rendered_text == "SAY VoiceMuffin NOW"


def test_a_normal_user_target_takes_sentence_capitalization() -> None:
    proposal = render(
        "voice muffin and more",
        policy="smart",
        lexicon=user(entry("ur_vm", "voice muffin", written="voice muffin!")),
    )

    assert proposal.rendered_text == "Voice muffin! and more"


def test_a_preserved_punctuation_word_can_join_a_user_form() -> None:
    proposal = render(
        "period alpha",
        before_state=CARRIED_LITERAL,
        lexicon=user(entry("ur_pa", "period alpha", written="X")),
    )

    # The literal directive preserves "period" as ordinary text, so it is inside
    # the match run; the match then overlaps the escaped token and is vetoed.
    assert proposal.rendered_text == "period alpha"
    assert decision(proposal, "ur_pa").outcome == "vetoed_by_literal"


# ---------------------------------------------------------------------------
# Snapshot identity and no-restart edits
# ---------------------------------------------------------------------------


def test_an_absent_snapshot_and_an_empty_one_render_identically() -> None:
    assert (
        render("et cetera", lexicon=None).rendered_text
        == render("et cetera", lexicon=user()).rendered_text
        == "etc."
    )


def test_a_snapshot_locale_mismatch_is_a_typed_failure() -> None:
    from voice_muffin.transcription.model import TextRenderFailure

    result = render_case(
        "et cetera",
        app="code",
        lexicon=user(entry("ur_x", "alpha", written="A"), locale="fr-FR"),
    ).result

    assert isinstance(result, TextRenderFailure)
    assert result.code == "unsupported_locale"
    assert result.details_code == "lexicon_locale_mismatch"


def test_a_store_edit_applies_to_the_next_utterance_without_a_restart(
    tmp_path: Path,
) -> None:
    app_config = session_config()
    store = LexiconStore(data_dir=tmp_path, locale="en-US")
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
        max_render_chars=app_config.transcription.max_render_chars,
        replacement_catalog=app_config.replacement_catalog,
        lexicon_store=store,
    )

    before = _dictate(consumer, app_config, "voice muffin")
    # The same consumer keeps serving; only the file on disk changes.
    store.save_user_replacement(
        ReplacementEntry(id="ur_vm", forms=("voice muffin",), written="Voice Muffin")
    )
    after = _dictate(consumer, app_config, "voice muffin")

    assert before.rendered_text == "voice muffin"
    assert before.replacement_decisions == ()
    assert after.rendered_text == "Voice Muffin"
    assert decision(after, "ur_vm").layer == "user"


def _dictate(
    consumer: RecordingMixedTextConsumer,
    app_config: AppConfig,
    text: str,
) -> TextInsertionProposal:
    """Drive one utterance through the consumer's real render path."""

    recorded = len(consumer.proposal_records)
    process(text, rich_backend(), consumer=consumer, app_config=app_config)
    assert len(consumer.proposal_records) == recorded + 1
    application = consumer.proposal_records[-1].application
    assert isinstance(application, TextInsertionProposal), application
    return application


# ---------------------------------------------------------------------------
# Identity and diagnostics
# ---------------------------------------------------------------------------


def test_a_user_layer_never_moves_the_configuration_generation() -> None:
    app_config = session_config()
    shipped_digest = app_config.replacement_catalog.identity.semantic_digest
    effective = effective_replacement_catalog(
        app_config.replacement_catalog,
        (entry("ur_vm", "voice muffin", written="Voice Muffin"),),
    )

    # The store contents are identified by the lexicon generation instead; a
    # file that changes after every correction must never invalidate the
    # cross-stage configuration basis.
    assert effective.shipped == app_config.replacement_catalog.entries
    assert (
        app_config.replacement_catalog.identity.semantic_digest == shipped_digest
    )
    assert session_config().configuration_generation == (
        app_config.configuration_generation
    )


def test_composition_leaves_both_store_digests_untouched() -> None:
    entries = (entry("ur_vm", "voice muffin", written="Voice Muffin"),)
    before = user(*entries).generation
    effective_replacement_catalog(load_default_replacement_catalog(), entries)

    assert user(*entries).generation == before


def test_the_change_event_names_every_shadowed_form(tmp_path: Path) -> None:
    from voice_muffin.runtime.events import LexiconChanged

    app_config = session_config()
    store = LexiconStore(data_dir=tmp_path, locale="en-US")
    published: list[LexiconChanged] = []
    session = CommandSession(
        app_config,
        (),
        rich_backend(),
        lexicon_store=store,
    )
    session._emit = published.append  # type: ignore[method-assign]

    store.save_user_replacement(
        ReplacementEntry(id="ur_etc", forms=("et cetera",), written="et al.")
    )

    change = published[-1]
    assert change.replacement_entries == 1
    assert [
        (value.form, value.shipped_entry_id, value.user_entry_id)
        for value in change.shadowed_forms
    ] == [("et cetera", "et_cetera", "ur_etc")]


def test_the_change_event_names_the_built_in_entries_the_user_changed(
    tmp_path: Path,
) -> None:
    from voice_muffin.runtime.events import LexiconChanged

    app_config = session_config()
    store = LexiconStore(
        data_dir=tmp_path,
        locale="en-US",
        shipped_replacements=app_config.replacement_catalog,
    )
    published: list[LexiconChanged] = []
    session = CommandSession(
        app_config,
        (),
        rich_backend(),
        lexicon_store=store,
    )
    session._emit = published.append  # type: ignore[method-assign]

    store.save_builtin_replacement(
        ReplacementEntry(id="three_d", forms=("three d",), written="3-D")
    )
    store.set_builtin_replacement_disabled("et_cetera", True)

    # Their decisions keep the shipped layer and id, so this is the evidence
    # that the text was not the default.
    assert published[-1].customized_builtins == ("three_d",)
    assert published[-1].disabled_builtins == ("et_cetera",)


def test_the_developer_tool_reports_shadowing_and_effective_forms(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner

    from voice_muffin.devtools.lexicon import app

    runner = CliRunner()
    added = runner.invoke(
        app,
        [
            "add",
            "--store",
            "replacements",
            "--data-dir",
            str(tmp_path),
            "--id",
            "ur_etc",
            "--written",
            "et al.",
            "--form",
            "et cetera",
        ],
    )
    assert added.exit_code == 0, added.output

    validated = runner.invoke(app, ["validate", "--data-dir", str(tmp_path)])

    assert validated.exit_code == 0, validated.output
    assert "Shadowed Shipped Forms" in validated.output
    assert "ur_etc" in validated.output
    assert "Effective matchable forms" in validated.output
