# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.m136_helpers import SHIPPED_APPLICATIONS
from tests.test_insertion_policy import endpoint_final
from tests.test_transcription_guidelines import observed_final
from voice_muffin.context.app_rules import (
    ContextPredicate,
    evaluate_context_predicate,
)
from voice_muffin.context.model import (
    ContextCaptureReceipt,
    ContextQuality,
    ContextSnapshot,
    SurroundingTextContext,
    WindowRef,
)
from voice_muffin.insertion.context_view import (
    EndpointFinalContext,
    ObservedFinalContext,
    UnavailableFinalContext,
    build_final_context,
    captured_left_context_available,
    classify_target_reliability,
    derive_effective_insertion_context,
    endpoint_platform_snapshot,
    final_context_predicate_view,
)
from voice_muffin.insertion.policy import (
    InsertionPolicyResolver,
    load_default_insertion_policy,
)
from voice_muffin.platform.base import CaptureGroup
from voice_muffin.runtime.context_status import NO_CHAIN, classify_context_status


def test_endpoint_target_requires_capture_receipt_not_snapshot_appearance() -> None:
    valid = endpoint_final(app="notepad")
    receipt = replace(
        valid.endpoint_capture,
        foreground_consistent=False,
    )

    unavailable = build_final_context(
        valid.identity,
        valid.endpoint_context,
        receipt,
        had_preceding_effects=False,
    )

    assert isinstance(unavailable, UnavailableFinalContext)
    assert unavailable.reason == "reliable_active_window_unavailable"
    assert unavailable.failed_required_fields == frozenset(
        {"windows.active_window"}
    )


def test_endpoint_focus_safety_leaves_cannot_be_inferred_from_windows_group() -> None:
    valid = endpoint_final(app="notepad")
    receipt = ContextCaptureReceipt(
        snapshot_id=valid.endpoint_capture.snapshot_id,
        environment_generation=(
            valid.endpoint_capture.environment_generation
        ),
        requested_groups=frozenset({CaptureGroup.WINDOWS}),
        obtained_groups=frozenset({CaptureGroup.WINDOWS}),
        foreground_consistent=True,
        active_window=valid.endpoint_capture.active_window,
    )

    unavailable = build_final_context(
        valid.identity,
        valid.endpoint_context,
        receipt,
        had_preceding_effects=False,
    )

    assert isinstance(unavailable, UnavailableFinalContext)
    assert "focus.owner_window" in unavailable.failed_required_fields
    # Observe-only: focus.is_password is no longer a required safety leaf.
    assert "focus.is_password" not in unavailable.failed_required_fields
    assert "focus.is_editable" in unavailable.failed_required_fields


def test_observed_target_replaces_endpoint_app_without_stale_layer_fallback() -> None:
    final = observed_final(
        endpoint_app="code",
        observed_app="windowsterminal",
    )
    authoritative = final_context_predicate_view(final)
    stale_endpoint = final_context_predicate_view(final, source="endpoint")
    policy = InsertionPolicyResolver(
        load_default_insertion_policy()
    ).resolve(
        final,
        configuration_generation="generation",
        applications=SHIPPED_APPLICATIONS,
    )

    assert isinstance(final, ObservedFinalContext)
    assert authoritative.source == "execution_observation"
    assert authoritative.app == "windowsterminal"
    assert stale_endpoint.app is None
    assert "app" in stale_endpoint.unavailable_fields
    # The observed window's application decides, as authored.
    terminal = SHIPPED_APPLICATIONS.entry("windows_terminal")
    assert terminal is not None
    assert policy.name == terminal.definition.behaviors.typing
    assert (policy.source, policy.matched_application_id) == (
        "application", "windows_terminal"
    )
    assert policy.used_observation


def test_transaction_locale_and_profile_survive_observation_source_switch() -> None:
    final = observed_final()
    endpoint_layer = final_context_predicate_view(
        final,
        source="endpoint",
    )
    evaluation = evaluate_context_predicate(
        ContextPredicate(locale="en-US", profile_id="default"),
        endpoint_layer,
    )

    assert evaluation.matches
    assert endpoint_layer.locale == "en-us"
    assert endpoint_layer.profile_id == "default"
    assert endpoint_layer.app is None


def test_observation_identity_mismatch_rejects_instead_of_rerouting() -> None:
    endpoint = endpoint_final(app="notepad")
    observed = observed_final().observation
    mismatched = replace(observed, program_id="other-program")

    with pytest.raises(ValueError, match="identity"):
        build_final_context(
            endpoint.identity,
            endpoint.endpoint_context,
            endpoint.endpoint_capture,
            had_preceding_effects=True,
            observation=mismatched,
        )


def test_adjacent_edges_are_independent_from_distant_truncation() -> None:
    contiguous_but_truncated = SurroundingTextContext(
        before="retained suffix",
        before_truncated=True,
        before_edge="contiguous",
        after_edge="document_edge",
    )
    unknown_empty = SurroundingTextContext(
        before="",
        before_truncated=False,
        before_edge="unknown",
    )
    gapped = SurroundingTextContext(before_edge="gapped")

    assert contiguous_but_truncated.before_edge == "contiguous"
    assert contiguous_but_truncated.before_truncated
    assert contiguous_but_truncated.after_edge == "document_edge"
    assert unknown_empty.before_edge == "unknown"
    assert gapped.before_edge == "gapped"


def test_final_context_variants_are_mutually_exclusive() -> None:
    endpoint = endpoint_final(app="notepad")
    observed = observed_final()

    assert isinstance(endpoint, EndpointFinalContext)
    assert not isinstance(endpoint, ObservedFinalContext)
    assert isinstance(observed, ObservedFinalContext)
    assert not isinstance(observed, EndpointFinalContext)
    with pytest.raises(ValueError, match="cannot also select"):
        build_final_context(
            endpoint.identity,
            endpoint.endpoint_context,
            endpoint.endpoint_capture,
            had_preceding_effects=False,
            observation=observed.observation,
        )


def test_whole_target_app_mode_replaces_provider_text_with_document_edges() -> None:
    endpoint = endpoint_final(app="chrome")
    assert endpoint.endpoint_context.focus is not None
    snapshot = replace(
        endpoint.endpoint_context,
        focus=replace(
            endpoint.endpoint_context.focus,
            text_entry_mode="replace_entire_target",
        ),
        surrounding_text=SurroundingTextContext(
            before="old cell value",
            after="stale provider suffix",
            before_edge="contiguous",
            after_edge="contiguous",
        ),
    )
    rebuilt = build_final_context(
        endpoint.identity,
        snapshot,
        endpoint.endpoint_capture,
        had_preceding_effects=False,
    )
    assert isinstance(rebuilt, EndpointFinalContext)

    effective = derive_effective_insertion_context(rebuilt)

    assert effective.left_text == effective.right_text == ""
    assert effective.left_edge == effective.right_edge == "document_edge"
    assert effective.left_context_source == effective.right_context_source == (
        "app_rule"
    )
    assert effective.left_text_reaches_document_start
    assert effective.right_text_reaches_document_end
    assert not effective.left_object_barrier_applied
    assert not effective.right_object_barrier_applied
    assert not effective.left_text_truncated
    assert not effective.right_text_truncated
    assert not effective.replacing_selection


def test_ordinary_editable_focus_keeps_provider_adjacent_context() -> None:
    endpoint = endpoint_final(app="chrome")
    snapshot = replace(
        endpoint.endpoint_context,
        surrounding_text=SurroundingTextContext(
            before="actual editor left",
            after="actual editor right",
            before_edge="contiguous",
            after_edge="contiguous",
        ),
    )
    rebuilt = build_final_context(
        endpoint.identity,
        snapshot,
        endpoint.endpoint_capture,
        had_preceding_effects=False,
    )
    assert isinstance(rebuilt, EndpointFinalContext)

    effective = derive_effective_insertion_context(rebuilt)

    assert effective.left_text == "actual editor left"
    assert effective.right_text == "actual editor right"
    assert effective.left_context_source == "captured"
    assert effective.right_context_source == "captured"
    assert not effective.left_text_truncated
    assert not effective.right_text_truncated


def _reliability_variants() -> list[tuple[str, ContextSnapshot, ContextCaptureReceipt]]:
    endpoint = endpoint_final(app="chrome")
    snapshot = endpoint.endpoint_context
    receipt = endpoint.endpoint_capture
    focus = snapshot.focus
    assert focus is not None
    surrounding = SurroundingTextContext(
        before="left",
        after="right",
        before_edge="contiguous",
        after_edge="contiguous",
    )
    return [
        ("reliable", replace(snapshot, surrounding_text=surrounding), receipt),
        ("noneditable", replace(snapshot, focus=replace(focus, is_editable=False)), receipt),
        ("unknown_editable", replace(snapshot, focus=replace(focus, is_editable=None)), receipt),
        (
            "conflicting_owner",
            replace(snapshot, focus=replace(focus, owner_window=WindowRef("test", "other"))),
            receipt,
        ),
        ("no_owner", replace(snapshot, focus=replace(focus, owner_window=None)), receipt),
        ("foreground_changed", snapshot, replace(receipt, foreground_consistent=False)),
        (
            "app_rule",
            replace(
                snapshot,
                focus=replace(focus, text_entry_mode="replace_entire_target"),
                surrounding_text=surrounding,
            ),
            receipt,
        ),
        (
            "left_edge_unavailable",
            replace(
                snapshot,
                surrounding_text=surrounding,
                quality=ContextQuality(unavailable_fields=("surrounding_text.before",)),
            ),
            receipt,
        ),
    ]


@pytest.mark.parametrize("allow_unknown_editability", [True, False])
def test_context_status_agrees_with_final_target_and_left_context_source(
    allow_unknown_editability: bool,
) -> None:
    identity = endpoint_final(app="chrome").identity
    for name, snapshot, receipt in _reliability_variants():
        final = build_final_context(
            identity,
            snapshot,
            receipt,
            had_preceding_effects=False,
            allow_unknown_editability=allow_unknown_editability,
        )
        status = classify_context_status(
            snapshot,
            chain=NO_CHAIN,
            source="endpoint",
            receipt=receipt,
            allow_unknown_editability=allow_unknown_editability,
        )
        platform = endpoint_platform_snapshot(snapshot, receipt)

        if isinstance(final, UnavailableFinalContext):
            assert (status.target, status.target_reason) == ("no_target", final.reason), name
            continue
        statuses = {row.field: row.status for row in final.target.field_evidence}
        assert classify_target_reliability(
            platform,
            statuses,
            allow_unknown_editability=allow_unknown_editability,
        ) == final.target.reliability, name
        assert status.target_reason == final.target.reliability, name
        effective = derive_effective_insertion_context(final)
        assert captured_left_context_available(platform, statuses) == (
            effective.left_context_source == "captured"
        ), name
        assert status.captured_left_context == (
            effective.left_context_source == "captured"
        ), name


def test_effective_context_carries_provider_and_local_truncation_explicitly() -> None:
    endpoint = endpoint_final(app="chrome")
    snapshot = replace(
        endpoint.endpoint_context,
        surrounding_text=SurroundingTextContext(
            before="abcdef",
            after="uvwxyz",
            before_truncated=True,
            after_truncated=False,
            before_edge="contiguous",
            after_edge="contiguous",
        ),
    )
    rebuilt = build_final_context(
        endpoint.identity,
        snapshot,
        endpoint.endpoint_capture,
        had_preceding_effects=False,
    )
    assert isinstance(rebuilt, EndpointFinalContext)

    effective = derive_effective_insertion_context(
        rebuilt,
        max_adjacent_chars=3,
    )

    assert effective.left_text == "def"
    assert effective.right_text == "uvw"
    assert effective.left_text_truncated
    assert effective.right_text_truncated
