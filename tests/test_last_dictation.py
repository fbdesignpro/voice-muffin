# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from voice_muffin.commands.model import IdentifierStyle, LastDictationTransform
from voice_muffin.commands.render import render_identifier
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    ElementRef,
    FocusContext,
    LastDictationSummary,
    SelectionContext,
    SurroundingTextContext,
    VoiceMuffinContext,
    WindowCatalog,
    WindowRef,
)
from voice_muffin.platform.base import PlatformContextSnapshot
from voice_muffin.runtime.events import PreviousDictationCommandResolved
from voice_muffin.runtime.guarded_text import utf16_units
from voice_muffin.runtime.last_dictation import (
    LAST_DICTATION_REASON_CLASSIFICATIONS,
    LAST_DICTATION_REASON_REGISTRY_OPEN,
    LastDictationRecord,
    PhaseARefusal,
    PhaseBRefusal,
    RecordSelectionRequest,
    TransformedTarget,
    VerifiedTarget,
    evaluate_phase_a_initial,
    evaluate_phase_a_readback,
    evaluate_phase_b_transform,
    is_tappable_record_text,
)

WINDOW = WindowRef("test", "window")
OTHER_WINDOW = WindowRef("test", "other-window")
ELEMENT = ElementRef("test", "editor")
OTHER_ELEMENT = ElementRef("test", "other-editor")
DEFAULT_WINDOWS = WindowCatalog(active_window=WINDOW)
DEFAULT_FOCUS = FocusContext(
    element_ref=ELEMENT,
    is_editable=True,
    is_password=False,
)
DEFAULT_SELECTION = SelectionContext(is_collapsed=True)
DEFAULT_SURROUNDING = SurroundingTextContext(
    before="prefix hello",
    before_edge="contiguous",
)
DEFAULT_CAPABILITIES = CapabilityReport(
    can_get_focused_element=True,
    can_get_selection_text=True,
    can_get_surrounding_text=True,
    can_send_keys=True,
)


def test_record_summary_and_verified_target_shapes_are_strict() -> None:
    record = _record(" hello", intrinsic=(1, 6))

    assert record.intrinsic_text == "hello"
    assert record.summary() == LastDictationSummary(
        present=True,
        intrinsic_length=5,
        visible_length=6,
        execution_mode="live",
        source_utterance_id="source-utterance",
    )
    with pytest.raises(ValueError, match="nonempty"):
        replace(record, intrinsic_start=1, intrinsic_end=1)
    with pytest.raises(ValueError, match="UTF-16"):
        replace(record, visible_utf16_units=99)
    with pytest.raises(ValueError, match="whole selection"):
        VerifiedTarget("selection", "hello", 1, 5)


def test_reason_registry_is_closed_with_exact_classifications() -> None:
    expected = {
        "selection_state_unknown": "pre_effect",
        "scope_unstable": "pre_effect",
        "no_record": "pre_effect",
        "scope_changed": "pre_effect",
        "target_not_editable": "pre_effect",
        "target_is_password": "pre_effect",
        "verification_unavailable": "pre_effect",
        "span_not_tappable": "pre_effect",
        "text_not_adjacent": "pre_effect",
        "selection_failed": "pre_effect",
        "selection_mismatch": "pre_effect",
        "no_correction_candidates": "pre_effect",
        "chooser_unavailable": "pre_effect",
        "correction_target_changed": "pre_effect",
        "transform_no_op": "pre_effect",
        "effect_failed": "post_effect",
        "state_publication_failed": "post_effect",
    }

    assert not LAST_DICTATION_REASON_REGISTRY_OPEN
    assert dict(LAST_DICTATION_REASON_CLASSIFICATIONS) == expected


def test_previous_dictation_event_enforces_the_closed_reason_registry() -> None:
    with pytest.raises(ValueError, match="not registered"):
        PreviousDictationCommandResolved(
            utterance_id="utt",
            program_id="utt:text.cap_that",
            verb="cap",
            target_source="record",
            stage="transform",
            reason_code="invented",  # type: ignore[arg-type]
            reason_classification="pre_effect",
            resolved=False,
        )
    with pytest.raises(ValueError, match="classification differs"):
        PreviousDictationCommandResolved(
            utterance_id="utt",
            program_id="utt:text.cap_that",
            verb="cap",
            target_source="record",
            stage="effect",
            reason_code="effect_failed",
            reason_classification="pre_effect",
            resolved=False,
        )


@pytest.mark.parametrize(
    ("transform", "source", "expected"),
    [
        ("cap", "nASA report", "NASA Report"),
        ("cap", "123 alpha BETA", "123 Alpha BETA"),
        ("upper", "Mixed case", "MIXED CASE"),
        ("lower", "Mixed CASE", "mixed case"),
        ("snake", "player count", "player_count"),
        ("kebab", "player count", "player-count"),
        ("camel", "player count", "playerCount"),
        ("pascal", "player count", "PlayerCount"),
        ("title", "player count", "Player Count"),
    ],
)
def test_phase_b_transform_table_rewrites_the_intrinsic_span(
    transform: LastDictationTransform,
    source: str,
    expected: str,
) -> None:
    target = VerifiedTarget("record", f" {source} ", 1, len(source) + 1)

    result = evaluate_phase_b_transform(target, transform)

    assert result == TransformedTarget(
        "record",
        f" {expected} ",
        1,
        len(expected) + 1,
    )


def test_cap_capitalizes_each_word_and_keeps_everything_else() -> None:
    source = "nASA report,\n don't  (eBay) 'quoted' 3d"
    result = evaluate_phase_b_transform(
        VerifiedTarget("record", source, 0, len(source)),
        "cap",
    )

    assert isinstance(result, TransformedTarget)
    # Only each word's first cased character changes; punctuation, the
    # newline, the double space and inner capitals survive.
    assert result.intrinsic_text == "NASA Report,\n Don't  (EBay) 'Quoted' 3D"


@pytest.mark.parametrize(
    ("transform", "style"),
    [
        ("snake", IdentifierStyle(case="lower", join="_")),
        ("kebab", IdentifierStyle(case="lower", join="-")),
        ("camel", IdentifierStyle(case="camel")),
        ("pascal", IdentifierStyle(case="pascal")),
        ("title", IdentifierStyle(case="title")),
    ],
)
def test_identifier_transforms_delegate_to_the_existing_renderer(
    transform: LastDictationTransform,
    style: IdentifierStyle,
) -> None:
    result = evaluate_phase_b_transform(
        VerifiedTarget("selection", "player count", 0, 12),
        transform,
    )

    assert isinstance(result, TransformedTarget)
    assert result.text == render_identifier(("player", "count"), style)


def test_quote_adds_straight_quotes_outside_the_new_intrinsic_span() -> None:
    result = evaluate_phase_b_transform(
        VerifiedTarget("record", " hello ", 1, 6),
        "quote",
    )

    assert result == TransformedTarget(
        "record",
        ' "hello" ',
        2,
        7,
    )
    assert "\u201c" not in result.text
    assert "\u201d" not in result.text


@pytest.mark.parametrize(
    ("target", "transform"),
    [
        (VerifiedTarget("record", "NASA", 0, 4), "cap"),
        (VerifiedTarget("record", "123 !!!", 0, 7), "cap"),
        (VerifiedTarget("record", '"hello"', 1, 6), "quote"),
        (VerifiedTarget("record", "player_count", 0, 12), "snake"),
        (VerifiedTarget("record", "!!!", 0, 3), "snake"),
    ],
)
def test_phase_b_transform_no_op_routes_are_pre_effect(
    target: VerifiedTarget,
    transform: LastDictationTransform,
) -> None:
    result = evaluate_phase_b_transform(target, transform)

    assert result == PhaseBRefusal(
        "transform_no_op",
        "transform",
        target.source,
    )
    assert result.classification == "pre_effect"


def test_unknown_selection_state_refuses_before_branch_selection() -> None:
    result = evaluate_phase_a_initial(
        _context(selection=SelectionContext(is_collapsed=None)),
        _record("hello"),
        foreground_consistent=True,
        record_window_matches=True,
    )

    _assert_refusal(
        result,
        "selection_state_unknown",
        "unresolved",
        "classify",
    )


def test_selection_branch_accepts_multiline_astral_text_and_uses_whole_span() -> None:
    text = "first line\nsecond \U0001f600"
    result = evaluate_phase_a_initial(
        _context(selection=SelectionContext(text=text, is_collapsed=False)),
        None,
        foreground_consistent=True,
    )

    assert result == VerifiedTarget(
        source="selection",
        text=text,
        intrinsic_start=0,
        intrinsic_end=len(text),
    )


@pytest.mark.parametrize(
    ("selection", "can_read"),
    [
        (SelectionContext(text=None, is_collapsed=False), True),
        (
            SelectionContext(
                text="truncated",
                is_collapsed=False,
                text_truncated=True,
            ),
            True,
        ),
        (SelectionContext(text="visible", is_collapsed=False), False),
    ],
)
def test_selection_branch_requires_complete_readable_text(
    selection: SelectionContext,
    can_read: bool,
) -> None:
    result = evaluate_phase_a_initial(
        _context(
            selection=selection,
            capabilities=_capabilities(can_get_selection_text=can_read),
        ),
        None,
        foreground_consistent=True,
    )

    _assert_refusal(
        result,
        "verification_unavailable",
        "selection",
        "readability",
    )


def test_selection_branch_scope_and_capability_refusals_are_branch_scoped() -> None:
    selected = SelectionContext(text="selected", is_collapsed=False)

    unstable = evaluate_phase_a_initial(
        _context(selection=selected),
        None,
        foreground_consistent=False,
    )
    noneditable = evaluate_phase_a_initial(
        _context(
            selection=selected,
            focus=FocusContext(
                element_ref=ELEMENT,
                is_editable=False,
                is_password=False,
            ),
        ),
        None,
        foreground_consistent=True,
    )
    password = evaluate_phase_a_initial(
        _context(
            selection=selected,
            focus=FocusContext(
                element_ref=ELEMENT,
                is_editable=True,
                is_password=True,
            ),
        ),
        None,
        foreground_consistent=True,
    )

    _assert_refusal(unstable, "scope_unstable", "selection", "scope")
    _assert_refusal(
        noneditable,
        "target_not_editable",
        "selection",
        "capability",
    )
    # Observe-only: a password focus no longer refuses the selection branch
    # (see AGENTS.md core design decision).
    assert isinstance(password, VerifiedTarget)


# Observe-only: relaxing editability is the only remaining capability gate;
# a password focus never refuses (see AGENTS.md core design decision).
def test_select_that_relaxes_editability_and_ignores_password() -> None:
    selected = SelectionContext(text="selected", is_collapsed=False)
    noneditable_context = _context(
        selection=selected,
        focus=FocusContext(
            element_ref=ELEMENT,
            is_editable=False,
            is_password=False,
        ),
    )
    password_context = replace(
        noneditable_context,
        focus=FocusContext(
            element_ref=ELEMENT,
            is_editable=False,
            is_password=True,
        ),
    )

    assert isinstance(
        evaluate_phase_a_initial(
            noneditable_context,
            None,
            foreground_consistent=True,
            require_editable=False,
        ),
        VerifiedTarget,
    )
    assert isinstance(
        evaluate_phase_a_initial(
            password_context,
            None,
            foreground_consistent=True,
            require_editable=False,
        ),
        VerifiedTarget,
    )


def test_collapsed_caret_requires_a_private_record() -> None:
    result = evaluate_phase_a_initial(
        _context(),
        None,
        foreground_consistent=True,
        record_window_matches=True,
    )

    _assert_refusal(result, "no_record", "record", "resolve")


@pytest.mark.parametrize(
    ("case", "foreground_consistent", "window_matches"),
    [
        ("foreground", False, True),
        ("comparison", True, False),
        ("window", True, False),
        ("element", True, True),
    ],
)
def test_record_branch_requires_exact_scope(
    case: str,
    foreground_consistent: bool,
    window_matches: bool,
) -> None:
    context = _context()
    if case == "window":
        context = replace(
            context,
            windows=WindowCatalog(active_window=OTHER_WINDOW),
        )
    elif case == "element":
        context = replace(
            context,
            focus=FocusContext(
                element_ref=OTHER_ELEMENT,
                is_editable=True,
                is_password=False,
            ),
        )
    result = evaluate_phase_a_initial(
        context,
        _record("hello"),
        foreground_consistent=foreground_consistent,
        record_window_matches=window_matches,
    )

    _assert_refusal(result, "scope_changed", "record", "scope")


def test_record_branch_checks_editability_and_readability() -> None:
    noneditable = evaluate_phase_a_initial(
        _context(
            focus=FocusContext(
                element_ref=ELEMENT,
                is_editable=False,
                is_password=False,
            )
        ),
        _record("hello"),
        foreground_consistent=True,
        record_window_matches=True,
    )
    # Observe-only: a password focus no longer refuses the record branch
    # (see AGENTS.md core design decision).
    password_record = _record("hello")
    password = evaluate_phase_a_initial(
        _context(
            focus=FocusContext(
                element_ref=ELEMENT,
                is_editable=True,
                is_password=True,
            )
        ),
        password_record,
        foreground_consistent=True,
        record_window_matches=True,
    )
    no_selection_readback = evaluate_phase_a_initial(
        _context(
            capabilities=_capabilities(can_get_selection_text=False)
        ),
        _record("hello"),
        foreground_consistent=True,
        record_window_matches=True,
    )
    missing_advertised_surrounding = evaluate_phase_a_initial(
        _context(surrounding_text=None),
        _record("hello"),
        foreground_consistent=True,
        record_window_matches=True,
    )

    _assert_refusal(
        noneditable,
        "target_not_editable",
        "record",
        "capability",
    )
    assert password == RecordSelectionRequest(password_record)
    _assert_refusal(
        no_selection_readback,
        "verification_unavailable",
        "record",
        "readability",
    )
    _assert_refusal(
        missing_advertised_surrounding,
        "verification_unavailable",
        "record",
        "readability",
    )


@pytest.mark.parametrize(
    "text",
    [
        "first\nsecond",
        "astral \U0001f600",
        "combining e\u0301",
        "variation \ufe0f",
    ],
)
def test_record_branch_refuses_untappable_unicode(text: str) -> None:
    result = evaluate_phase_a_initial(
        _context(
            surrounding_text=SurroundingTextContext(
                before=text,
                before_edge="contiguous",
            )
        ),
        _record(text),
        foreground_consistent=True,
        record_window_matches=True,
    )

    assert not is_tappable_record_text(text)
    _assert_refusal(
        result,
        "span_not_tappable",
        "record",
        "tappability",
    )


def test_record_branch_refuses_over_cap_and_nonadjacent_text() -> None:
    over_cap = evaluate_phase_a_initial(
        _context(),
        _record("hello"),
        foreground_consistent=True,
        record_window_matches=True,
        max_selection_units=4,
    )
    not_adjacent = evaluate_phase_a_initial(
        _context(
            surrounding_text=SurroundingTextContext(
                before="different",
                before_edge="contiguous",
            )
        ),
        _record("hello"),
        foreground_consistent=True,
        record_window_matches=True,
    )
    gapped = evaluate_phase_a_initial(
        _context(
            surrounding_text=SurroundingTextContext(
                before="hello",
                before_edge="gapped",
            )
        ),
        _record("hello"),
        foreground_consistent=True,
        record_window_matches=True,
    )

    _assert_refusal(
        over_cap,
        "span_not_tappable",
        "record",
        "tappability",
    )
    _assert_refusal(
        not_adjacent,
        "text_not_adjacent",
        "record",
        "adjacency",
    )
    _assert_refusal(
        gapped,
        "text_not_adjacent",
        "record",
        "adjacency",
    )


def test_record_branch_supports_read_only_and_select_then_verify_paths() -> None:
    record = _record("hello")
    read_only = evaluate_phase_a_initial(
        _context(),
        record,
        foreground_consistent=True,
        record_window_matches=True,
    )
    fallback = evaluate_phase_a_initial(
        _context(
            surrounding_text=None,
            capabilities=_capabilities(can_get_surrounding_text=False),
        ),
        record,
        foreground_consistent=True,
        record_window_matches=True,
    )

    assert read_only == RecordSelectionRequest(record)
    assert fallback == RecordSelectionRequest(record)


@pytest.mark.parametrize(
    ("recorded", "selected"),
    [
        ("Hello", "hello"),
        ('say "hello"', "say \u201chello\u201d"),
        ("\u00e9", "e\u0301"),
    ],
)
def test_record_readback_uses_exact_non_normalized_equality(
    recorded: str,
    selected: str,
) -> None:
    result = evaluate_phase_a_readback(
        _record(recorded),
        SelectionContext(text=selected, is_collapsed=False),
    )

    _assert_refusal(
        result,
        "selection_mismatch",
        "record",
        "readback",
    )


@pytest.mark.parametrize(
    "selection",
    [
        None,
        SelectionContext(text="hello", is_collapsed=True),
        SelectionContext(text=None, is_collapsed=False),
        SelectionContext(
            text="hello",
            is_collapsed=False,
            text_truncated=True,
        ),
    ],
)
def test_record_readback_requires_a_complete_noncollapsed_selection(
    selection: SelectionContext | None,
) -> None:
    result = evaluate_phase_a_readback(_record("hello"), selection)

    _assert_refusal(
        result,
        "selection_failed",
        "record",
        "readback",
    )


def test_record_readback_returns_record_intrinsic_span() -> None:
    record = _record(" hello ", intrinsic=(1, 6))

    assert evaluate_phase_a_readback(
        record,
        SelectionContext(text=" hello ", is_collapsed=False),
    ) == VerifiedTarget("record", " hello ", 1, 6)


def test_public_summary_is_never_used_as_phase_a_authority() -> None:
    summary = LastDictationSummary(
        present=True,
        intrinsic_length=99,
        visible_length=100,
        execution_mode="recording",
        source_utterance_id="fabricated",
    )
    selected_context = _snapshot_with_summary(
        summary,
        SelectionContext(text="user authority", is_collapsed=False),
    )
    collapsed_context = _snapshot_with_summary(
        summary,
        SelectionContext(is_collapsed=True),
    )

    selected = evaluate_phase_a_initial(
        selected_context,
        None,
        foreground_consistent=True,
    )
    collapsed = evaluate_phase_a_initial(
        collapsed_context,
        None,
        foreground_consistent=True,
        record_window_matches=True,
    )

    assert selected == VerifiedTarget(
        "selection",
        "user authority",
        0,
        len("user authority"),
    )
    _assert_refusal(collapsed, "no_record", "record", "resolve")


def _record(
    text: str,
    *,
    intrinsic: tuple[int, int] | None = None,
) -> LastDictationRecord:
    span = intrinsic or (0, len(text))
    return LastDictationRecord(
        visible_text=text,
        intrinsic_start=span[0],
        intrinsic_end=span[1],
        visible_utf16_units=utf16_units(text),
        window_ref=WINDOW,
        element_ref=ELEMENT,
        execution_mode="live",
        source_utterance_id="source-utterance",
        source_program_id="source-program",
        created_at=1.0,
    )


def _capabilities(
    *,
    can_get_selection_text: bool = True,
    can_get_surrounding_text: bool = True,
) -> CapabilityReport:
    return CapabilityReport(
        can_get_focused_element=True,
        can_get_selection_text=can_get_selection_text,
        can_get_surrounding_text=can_get_surrounding_text,
        can_send_keys=True,
    )


def _context(
    *,
    windows: WindowCatalog = DEFAULT_WINDOWS,
    focus: FocusContext | None = DEFAULT_FOCUS,
    selection: SelectionContext | None = DEFAULT_SELECTION,
    surrounding_text: SurroundingTextContext | None = DEFAULT_SURROUNDING,
    capabilities: CapabilityReport = DEFAULT_CAPABILITIES,
) -> PlatformContextSnapshot:
    return PlatformContextSnapshot(
        windows=windows,
        focus=focus,
        selection=selection,
        surrounding_text=surrounding_text,
        capabilities=capabilities,
        foreground_consistent=True,
    )


def _snapshot_with_summary(
    summary: LastDictationSummary,
    selection: SelectionContext,
) -> ContextSnapshot:
    context = _context(selection=selection)
    return ContextSnapshot(
        snapshot_id="snapshot",
        utterance_id="utterance",
        environment_generation=1,
        windows=context.windows,
        focus=context.focus,
        selection=context.selection,
        surrounding_text=context.surrounding_text,
        voice_muffin=VoiceMuffinContext(last_dictation=summary),
        capabilities=context.capabilities,
    )


def _assert_refusal(
    result: object,
    reason: str,
    source: str,
    stage: str,
) -> None:
    assert isinstance(result, PhaseARefusal)
    assert result.reason_code == reason
    assert result.target_source == source
    assert result.stage == stage
    assert result.classification == "pre_effect"
