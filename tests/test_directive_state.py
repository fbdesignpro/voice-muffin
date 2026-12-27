# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any, cast

import pytest

from voice_muffin.context.directive_state import (
    AppliedDirectiveStateOrigin,
    BuiltInDirectiveStateOrigin,
    DirectiveState,
    directive_state_fingerprint,
    migrate_legacy_directive_state,
)


def test_default_directive_state_is_typed_frozen_hashable_and_bounded() -> None:
    state = DirectiveState()

    assert state.caps == "normal"
    assert state.next_token_case is None
    assert state.word_join == "preserve"
    assert not state.suppress_next_boundary
    assert state.next_number_style is None
    assert not state.literal_next
    assert state.provenance == (BuiltInDirectiveStateOrigin(),)
    assert state.active_slots == frozenset({"persistent_capitalization"})
    assert hash(state) == hash(DirectiveState())
    assert directive_state_fingerprint(state) == directive_state_fingerprint(
        DirectiveState()
    )
    with pytest.raises(FrozenInstanceError):
        state.caps = "upper"
    with pytest.raises(AttributeError):
        state.provenance.append(BuiltInDirectiveStateOrigin())  # type: ignore[attr-defined]


def test_persistent_and_pending_capitalization_origins_can_coexist() -> None:
    persistent = AppliedDirectiveStateOrigin(
        directive_id="all_caps_on",
        utterance_id="utt",
        program_id="program",
        original_step_index=0,
        transition_kind="set_persistent_caps",
        axis="capitalization",
        state_slot="persistent_capitalization",
        active_value="upper",
    )
    pending = AppliedDirectiveStateOrigin(
        directive_id="cap",
        utterance_id="utt",
        program_id="program",
        original_step_index=1,
        transition_kind="set_next_token_case",
        axis="capitalization",
        state_slot="next_token_capitalization",
        active_value="capitalized",
    )

    state = DirectiveState(
        caps="upper",
        next_token_case="capitalized",
        provenance=(pending, persistent),
    )

    assert state.provenance == (persistent, pending)
    assert state.origin_for("persistent_capitalization") is persistent
    assert state.origin_for("next_token_capitalization") is pending


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("caps", "title"),
        ("next_token_case", "normal"),
        ("word_join", "collapse"),
        ("next_number_style", "words"),
    ],
)
def test_closed_directive_state_values_reject_unknowns(
    field_name: str,
    value: object,
) -> None:
    values: dict[str, object] = {field_name: value}
    with pytest.raises(ValueError, match="unsupported"):
        DirectiveState(**cast(Any, values))


def test_state_rejects_mutable_duplicate_missing_and_inactive_provenance() -> None:
    with pytest.raises(TypeError, match="immutable tuple"):
        DirectiveState(provenance=cast(Any, [BuiltInDirectiveStateOrigin()]))
    with pytest.raises(ValueError, match="duplicate"):
        DirectiveState(
            provenance=(
                BuiltInDirectiveStateOrigin(),
                BuiltInDirectiveStateOrigin(),
            )
        )
    with pytest.raises(ValueError, match="missing"):
        DirectiveState(caps="upper", provenance=())

    pending = AppliedDirectiveStateOrigin(
        directive_id="no_space",
        utterance_id="utt",
        program_id="program",
        original_step_index=0,
        transition_kind="suppress_next_boundary",
        axis="spacing",
        state_slot="next_boundary_spacing",
        active_value=True,
    )
    with pytest.raises(ValueError, match="inactive"):
        DirectiveState(
            provenance=(BuiltInDirectiveStateOrigin(), pending),
        )


def test_state_rejects_origin_axis_transition_and_value_mismatches() -> None:
    with pytest.raises(ValueError, match="axis"):
        AppliedDirectiveStateOrigin(
            directive_id="bad",
            utterance_id="utt",
            program_id="program",
            original_step_index=0,
            transition_kind="suppress_next_boundary",
            axis="capitalization",
            state_slot="next_boundary_spacing",
            active_value=True,
        )
    with pytest.raises(ValueError, match="transition kind"):
        AppliedDirectiveStateOrigin(
            directive_id="bad",
            utterance_id="utt",
            program_id="program",
            original_step_index=0,
            transition_kind="set_literal_next",
            axis="spacing",
            state_slot="next_boundary_spacing",
            active_value=True,
        )
    with pytest.raises(ValueError, match="invalid value"):
        AppliedDirectiveStateOrigin(
            directive_id="bad",
            utterance_id="utt",
            program_id="program",
            original_step_index=0,
            transition_kind="suppress_next_boundary",
            axis="spacing",
            state_slot="next_boundary_spacing",
            active_value=cast(Any, False),
        )


def test_none_migrates_only_through_explicit_compatibility_function() -> None:
    assert migrate_legacy_directive_state(None) == DirectiveState()
    assert migrate_legacy_directive_state(DirectiveState()) == DirectiveState()
    with pytest.raises(TypeError, match="DirectiveState"):
        migrate_legacy_directive_state(cast(Any, object()))
