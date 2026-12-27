# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.commands.slots import (
    SlotResolutionFailure,
    adjudicate_text_target_evidence,
    text_search_scope,
)
from voice_muffin.context.model import (
    ContextCaptureReceipt,
    ContextQuality,
    ContextSnapshot,
    DocumentContext,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    WindowRef,
)
from voice_muffin.devtools.command_repl import _load_context_fixture, _synthetic_context
from voice_muffin.platform.base import CaptureGroup, PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.runtime.context_status import (
    NO_CHAIN,
    ChainState,
    ContextStatus,
    classify_context_status,
    tray_dot_state,
    what_works,
    with_continuity,
)

_ALL_GROUPS = frozenset(CaptureGroup)
# Only these fixtures use the command-REPL snapshot schema; the m17/m18/m20a
# files are pure rendering inputs with a different shape.
_FIXTURES = sorted(
    path
    for pattern in ("m12-*-context.json", "m14a-*-context.json", "phonetic-*-context.json")
    for path in Path("tests/fixtures").glob(pattern)
)
_VALID_CHAIN = ChainState(
    present=True,
    window_matches=True,
    counts_match=True,
    reason="chain_valid",
)


def _platform(**changes: object) -> PlatformContextSnapshot:
    return replace(DryRunBackend().platform_context, **changes)  # type: ignore[arg-type]


def _near_caret(**surrounding: object) -> PlatformContextSnapshot:
    values: dict[str, object] = {
        "before": "hello ",
        "before_edge": "contiguous",
        "after_edge": "contiguous",
        **surrounding,
    }
    return _platform(
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding_text=SurroundingTextContext(**values),  # type: ignore[arg-type]
    )


def _classify(
    platform: PlatformContextSnapshot,
    *,
    chain: ChainState = NO_CHAIN,
    allow_unknown_editability: bool = True,
) -> ContextStatus:
    return classify_context_status(
        platform,
        chain=chain,
        source="endpoint",
        environment_generation=7,
        allow_unknown_editability=allow_unknown_editability,
    )


def _focus(**changes: object) -> FocusContext:
    focus = DryRunBackend().platform_context.focus
    assert focus is not None
    return replace(focus, **changes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("changes", "allow_unknown", "expected"),
    [
        ({}, True, ("ok", "reliable")),
        ({"focus": "noneditable"}, True, ("noneditable", "known_noneditable")),
        ({"focus": "unknown_editable"}, True, ("unknown_editability", "insufficient")),
        (
            {"focus": "unknown_editable"},
            False,
            ("no_target", "editability_evidence_unavailable"),
        ),
        ({"focus": "other_owner"}, True, ("no_target", "conflicting")),
        ({"focus": "no_owner"}, True, ("no_target", "focus_owner_unavailable")),
        (
            {"foreground_consistent": False},
            True,
            ("no_target", "reliable_active_window_unavailable"),
        ),
    ],
)
def test_target_axis_maps_final_target_reliability(
    changes: dict[str, object],
    allow_unknown: bool,
    expected: tuple[str, str],
) -> None:
    focus_variants = {
        "noneditable": _focus(is_editable=False),
        "unknown_editable": _focus(is_editable=None),
        "other_owner": _focus(owner_window=WindowRef("dryrun", "other-window")),
        "no_owner": _focus(owner_window=None),
    }
    values = dict(changes)
    if "focus" in values:
        values["focus"] = focus_variants[str(values["focus"])]

    status = _classify(_platform(**values), allow_unknown_editability=allow_unknown)

    assert (status.target, status.target_reason) == expected
    assert status.environment_generation == 7


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        (
            _platform(
                document=DocumentContext(full_text="hello", full_text_available=True)
            ),
            ("document", "document_complete"),
        ),
        (_near_caret(), ("near_caret", "surrounding_contiguous")),
        (
            _near_caret(before_edge="document_edge"),
            ("near_caret", "surrounding_document_edge"),
        ),
        (
            replace(_near_caret(), obtained_groups=_ALL_GROUPS - {CaptureGroup.TEXT}),
            ("unknown", "text_group_not_obtained"),
        ),
        (_platform(), ("none", "surrounding_unavailable")),
        (
            replace(
                _near_caret(),
                quality=ContextQuality(approximate_fields=("surrounding_text.before",)),
            ),
            ("none", "before_unreliable"),
        ),
        (
            replace(_near_caret(), selection=SelectionContext(is_collapsed=False)),
            ("none", "selection_not_reliably_collapsed"),
        ),
        (_near_caret(before_truncated=True), ("none", "before_truncated")),
        (_near_caret(before_edge="gapped"), ("none", "before_edge_gapped")),
        (
            replace(
                _near_caret(),
                document=DocumentContext(
                    full_text="hello",
                    full_text_available=True,
                    full_text_truncated=True,
                ),
            ),
            ("near_caret", "surrounding_contiguous"),
        ),
    ],
)
def test_text_axis_uses_the_shared_search_scope(
    platform: PlatformContextSnapshot,
    expected: tuple[str, str],
) -> None:
    status = _classify(platform)

    assert (status.text, status.text_reason) == expected


def test_valid_chain_is_live_only_when_capture_supplies_no_left_boundary() -> None:
    captured = _classify(_near_caret(), chain=_VALID_CHAIN)
    uncaptured = _classify(_platform(), chain=_VALID_CHAIN)

    # Captured left text takes precedence over retained continuity.
    assert captured.captured_left_context is True
    assert (captured.continuity, captured.continuity_reason) == (
        "none",
        "captured_context_available",
    )
    assert uncaptured.captured_left_context is False
    assert (uncaptured.continuity, uncaptured.continuity_reason) == ("live", "chain_valid")


@pytest.mark.parametrize(
    "chain",
    [
        NO_CHAIN,
        ChainState(True, False, True, "active_window_changed"),
        ChainState(True, True, False, "external_keyboard_changed"),
        ChainState(True, None, None, "monitor_unavailable"),
    ],
)
def test_invalid_chain_reports_its_own_reason_before_capture_precedence(
    chain: ChainState,
) -> None:
    status = _classify(_near_caret(), chain=chain)

    assert (status.continuity, status.continuity_reason) == ("none", chain.reason)


def test_with_continuity_recomputes_only_the_continuity_axis() -> None:
    status = _classify(_platform(), chain=NO_CHAIN)

    updated = with_continuity(status, _VALID_CHAIN)

    assert (updated.continuity, updated.continuity_reason) == ("live", "chain_valid")
    assert replace(updated, continuity="none", continuity_reason="no_chain") == status


@pytest.mark.parametrize("password", [True, None, False])
def test_password_evidence_is_recorded_but_never_changes_an_axis(
    password: bool | None,
) -> None:
    platform = replace(_near_caret(), focus=_focus(is_password=password))

    status = _classify(platform, chain=_VALID_CHAIN)
    baseline = _classify(
        replace(_near_caret(), focus=_focus(is_password=False)),
        chain=_VALID_CHAIN,
    )

    assert status.is_password is password
    assert replace(status, is_password=False) == baseline


@pytest.mark.parametrize(
    ("status_changes", "expected"),
    [
        (
            {"text": "document", "captured_left_context": True},
            ("Smart, left boundary from captured text", "Anywhere in the document"),
        ),
        (
            {"text": "near_caret", "continuity": "live"},
            ("Smart, left boundary from the last dictation", "Near the caret"),
        ),
        (
            {"text": "none", "target": "unknown_editability"},
            (
                (
                    "Exact: no text next to the caret was available; no earlier "
                    "dictation has established usable continuity in this session "
                    "(editability unknown)"
                ),
                "Unavailable: no text next to the caret was available",
            ),
        ),
        (
            {
                "text": "unknown",
                "text_reason": "text_group_not_obtained",
                "continuity_reason": "external_keyboard_changed",
            },
            (
                (
                    "Exact: the text capture group was not obtained; keyboard input "
                    "occurred since the previous dictation"
                ),
                "Unknown: the text capture group was not obtained",
            ),
        ),
        (
            {"text": "none", "text_reason": "text_capture_unsupported", "target": "noneditable"},
            (
                "Refused: the target is not editable",
                "Unavailable: the application exposes no text for this control",
            ),
        ),
        (
            {
                "target": "no_target",
                "target_reason": "not_sampled_yet",
                "text": "unknown",
                "text_reason": "not_sampled_yet",
            },
            ("TBD: not sampled yet, the window changed", "TBD: not sampled yet"),
        ),
        (
            {"target": "no_target", "target_reason": "focus_owner_unavailable"},
            (
                (
                    "Unavailable: no reliable target, the focused control's window "
                    "could not be resolved"
                ),
                "Unavailable: no text next to the caret was available",
            ),
        ),
    ],
)
def test_what_works_names_dictation_and_select_support(
    status_changes: dict[str, object],
    expected: tuple[str, str],
) -> None:
    status = replace(
        ContextStatus(
            target="ok",
            target_reason="reliable",
            text="none",
            text_reason="surrounding_unavailable",
            continuity="none",
            continuity_reason="no_chain",
            environment_generation=0,
            is_password=None,
        ),
        **status_changes,  # type: ignore[arg-type]
    )

    assert what_works(status) == expected


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        (
            ("document.full_text_unsupported: provider returned no pattern",),
            ("none", "text_capture_unsupported"),
        ),
        (("text_capture_timed_out",), ("unknown", "text_capture_timed_out")),
        (
            ("uia_optional_budget_exhausted: surrounding_text.before",),
            ("unknown", "text_capture_timed_out"),
        ),
        (
            ("text_capture_blocked_by_focus_safety",),
            ("unknown", "text_capture_blocked"),
        ),
        ((), ("unknown", "text_group_not_obtained")),
        # A selection failure says nothing about the text group.
        (("selection_capture_blocked_by_focus_safety",), ("unknown", "text_group_not_obtained")),
    ],
)
def test_missing_text_group_names_its_cause_from_capture_errors(
    errors: tuple[str, ...],
    expected: tuple[str, str],
) -> None:
    platform = _platform(
        obtained_groups=frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.SELECTION}),
        quality=ContextQuality(unavailable_fields=("text",), errors=errors),
    )

    status = _classify(platform)

    assert (status.text, status.text_reason) == expected
    assert (status.target, status.target_reason) == ("ok", "reliable")


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"text": "document", "captured_left_context": True}, "smart_select"),
        ({"text": "near_caret", "continuity": "live"}, "smart_select"),
        ({"text": "none", "continuity": "live"}, "smart_no_select"),
        ({"text": "unknown", "continuity": "live"}, "smart_no_select"),
        ({"text": "none"}, "exact"),
        ({"text": "document", "target": "unknown_editability", "captured_left_context": True}, "smart_select"),
        ({"text": "document", "target": "noneditable", "captured_left_context": True}, "exact"),
        ({"target": "no_target", "target_reason": "focus_owner_unavailable"}, "exact"),
        (
            {
                "target": "no_target",
                "target_reason": "not_sampled_yet",
                "text": "unknown",
                "text_reason": "not_sampled_yet",
            },
            "unknown",
        ),
    ],
)
def test_tray_dot_state_folds_insertion_mode_and_selection(
    changes: dict[str, object],
    expected: str,
) -> None:
    status = replace(
        ContextStatus(
            target="ok",
            target_reason="reliable",
            text="none",
            text_reason="surrounding_unavailable",
            continuity="none",
            continuity_reason="no_chain",
            environment_generation=0,
            is_password=None,
        ),
        **changes,  # type: ignore[arg-type]
    )

    assert tray_dot_state(status) == expected


def test_classifier_requires_capture_evidence_and_a_classifiable_source() -> None:
    snapshot = ContextSnapshot(snapshot_id="snapshot")
    with pytest.raises(ValueError, match="receipt"):
        classify_context_status(snapshot, chain=NO_CHAIN, source="endpoint")
    with pytest.raises(ValueError, match="generation"):
        classify_context_status(_platform(), chain=NO_CHAIN, source="endpoint")
    with pytest.raises(ValueError, match="carries no capture"):
        classify_context_status(
            _platform(),
            chain=NO_CHAIN,
            source="continuity",
            environment_generation=0,
        )


def _snapshot_cases() -> list[tuple[str, ContextSnapshot]]:
    cases = [
        (path.name, _load_context_fixture(path, _synthetic_context("app", "Title")))
        for path in _FIXTURES
    ]
    for index, platform in enumerate(_TEXT_AXIS_PLATFORMS):
        cases.append(
            (
                f"hand-built-{index}",
                ContextSnapshot(
                    snapshot_id=f"hand-built-{index}",
                    windows=platform.windows,
                    focus=platform.focus,
                    selection=platform.selection,
                    document=platform.document,
                    surrounding_text=platform.surrounding_text,
                    quality=platform.quality,
                ),
            )
        )
    return cases


_TEXT_AXIS_PLATFORMS = (
    _platform(document=DocumentContext(full_text="hello", full_text_available=True)),
    _near_caret(),
    _near_caret(before_edge="document_edge"),
    _platform(),
    replace(
        _near_caret(),
        quality=ContextQuality(approximate_fields=("surrounding_text.before",)),
    ),
    replace(_near_caret(), selection=SelectionContext(is_collapsed=False)),
    _near_caret(before_truncated=True),
    _near_caret(before_edge="gapped"),
    # A complete document whose quality marks it unreliable is not searchable.
    replace(
        _near_caret(before_edge="gapped"),
        document=DocumentContext(full_text="hello", full_text_available=True),
        quality=ContextQuality(unavailable_fields=("document.full_text",)),
    ),
)


@pytest.mark.parametrize(
    "snapshot",
    [snapshot for _, snapshot in _snapshot_cases()],
    ids=[name for name, _ in _snapshot_cases()],
)
def test_search_scope_and_status_agree_with_text_target_adjudication(
    snapshot: ContextSnapshot,
) -> None:
    receipt = ContextCaptureReceipt(
        snapshot_id=snapshot.snapshot_id or "fixture",
        environment_generation=snapshot.environment_generation,
        requested_groups=_ALL_GROUPS,
        obtained_groups=_ALL_GROUPS,
        foreground_consistent=True,
        active_window=snapshot.windows.active_window,
    )
    phrase = ("zqxj", "absent", "phrase")
    adjudication = adjudicate_text_target_evidence(
        phrase,
        snapshot,
        SlotResolutionFailure("text_not_found"),
        continuity_tail=None,
    )
    scope = text_search_scope(snapshot)

    # A phrase absent from every capture is a definitive miss exactly when a
    # complete scope exists, so the status cannot overstate searchable text.
    assert (adjudication.evidence == "definitive_miss") == (scope != "none")
    status = classify_context_status(
        snapshot,
        chain=NO_CHAIN,
        source="endpoint",
        receipt=receipt,
    )
    assert status.text == {
        "document": "document",
        "surrounding": "near_caret",
        "none": "none",
    }[scope]
