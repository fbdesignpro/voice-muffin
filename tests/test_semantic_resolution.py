# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import replace

from voice_muffin.commands.model import (
    ActivateWindowStep,
    CommandMatch,
    CommandSpec,
    OpActivateWindow,
    OpSelectText,
    ResolvedTextTarget,
    ResolvedWindowTarget,
    SelectTextRangeStep,
    SlotSpec,
    TextStep,
)
from voice_muffin.commands.resolver import (
    REJECTION_DETAILS_MAX_CHARS,
    REJECTION_DETAILS_TRUNCATION_SUFFIX,
    CommandResolver,
    SlotResolutionFailure,
    TextResolution,
)
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    DocumentContext,
    ElementRef,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)

ACTIVE_REF = WindowRef("test", "active")


def test_static_capability_gate_runs_before_context_slot_resolution() -> None:
    calls = 0

    def slot_resolver(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: ContextSnapshot | None,
    ) -> CommandMatch:
        nonlocal calls
        del command, snapshot
        calls += 1
        return replace(match, slot_values={"target": _window_target()})

    resolver = CommandResolver(
        (_activation_spec(),),
        capabilities=CapabilityReport(),
        context_slot_resolver=slot_resolver,
    )

    result = resolver.resolve(
        "switch to code",
        "utt",
        replace(
            _snapshot(),
            capabilities=CapabilityReport(
                can_list_windows=True,
                can_activate_window=True,
            ),
        ),
    )

    assert result.rejection_reason == "unsupported"
    assert result.rejection_details == "missing capability: can_activate_window"
    assert calls == 0


def test_capable_backend_with_missing_context_returns_context_unavailable() -> None:
    resolver = CommandResolver(
        (_activation_spec(),),
        capabilities=CapabilityReport(can_activate_window=True),
    )

    result = resolver.resolve("switch to code", "utt", ContextSnapshot())

    assert result.rejection_reason == "context_unavailable"
    assert result.rejection_details == "window catalog is unavailable"


def test_static_report_wins_over_conflicting_snapshot_capabilities() -> None:
    def slot_resolver(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: ContextSnapshot | None,
    ) -> CommandMatch:
        del command, snapshot
        return replace(match, slot_values={"target": _window_target()})

    snapshot = replace(_snapshot(), capabilities=CapabilityReport())
    resolver = CommandResolver(
        (_activation_spec(),),
        capabilities=CapabilityReport(can_activate_window=True),
        context_slot_resolver=slot_resolver,
    )

    result = resolver.resolve("switch to code", "utt", snapshot)

    assert result.rejection_reason is None
    assert result.plan is not None
    assert result.plan.ops == (OpActivateWindow(_window_target()),)
    assert result.plan.preconditions.expected_active_window is None


def test_default_window_slot_registry_resolves_and_plans_the_top_match() -> None:
    chrome_ref = WindowRef("test", "chrome")
    chrome = WindowInfo(
        ref=chrome_ref,
        title="Voice Muffin — Docs",
        app_name="Google Chrome",
        is_visible=True,
    )
    snapshot = ContextSnapshot(
        windows=WindowCatalog(windows=(chrome,)),
        capabilities=CapabilityReport(can_list_windows=True),
    )
    resolver = CommandResolver(
        (_activation_spec(),),
        capabilities=CapabilityReport(can_activate_window=True),
    )

    result = resolver.resolve("switch to chrome/docs", "utt", snapshot)

    assert result.rejection_reason is None
    assert result.plan is not None
    target = ResolvedWindowTarget(
        chrome_ref,
        "Voice Muffin — Docs",
        "Google Chrome",
        4,
        ("chrome", "docs"),
    )
    assert result.matches[0].slot_values["target"] == target
    assert result.plan.ops == (OpActivateWindow(target),)


def test_context_resolution_failure_does_not_fall_through_to_lower_ranked_match() -> None:
    semantic = replace(_activation_spec(), priority=10)
    fallback = CommandSpec(
        id="fallback.switch",
        spoken_patterns=("switch to <target>",),
        slots={"target": SlotSpec("target", "dictation")},
        steps=(TextStep("fallback"),),
        priority=0,
    )
    resolver = CommandResolver(
        (fallback, semantic),
        capabilities=CapabilityReport(can_activate_window=True),
    )
    snapshot = ContextSnapshot(
        windows=WindowCatalog(
            windows=(
                WindowInfo(
                    WindowRef("test", "notes"),
                    app_name="Notepad",
                    title="Notes",
                    is_visible=True,
                ),
            )
        ),
        capabilities=CapabilityReport(can_list_windows=True),
    )

    result = resolver.resolve("switch to chrome", "utt", snapshot)

    assert result.matches[0].command_id == semantic.id
    assert any(match.command_id == fallback.id for match in result.matches[1:])
    assert result.plan is None
    assert result.rejection_reason == "window_not_found"


def test_selection_plan_leaves_resolver_with_mandatory_active_window_guard() -> None:
    target = _text_target()

    def slot_resolver(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: ContextSnapshot | None,
    ) -> CommandMatch:
        del command, snapshot
        return replace(match, slot_values={"phrase": target})

    resolver = CommandResolver(
        (_selection_spec(),),
        capabilities=CapabilityReport(can_select_text_range=True),
        context_slot_resolver=slot_resolver,
    )

    result = resolver.resolve("select player count", "utt", _snapshot())

    assert result.plan is not None
    assert result.plan.ops == (OpSelectText(target),)
    assert result.plan.preconditions.expected_active_window == ACTIVE_REF


def test_missing_reliable_active_window_never_reaches_slot_resolution_or_planning() -> None:
    calls = 0

    def slot_resolver(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: ContextSnapshot | None,
    ) -> CommandMatch:
        nonlocal calls
        del command, snapshot
        calls += 1
        return replace(match, slot_values={"phrase": _text_target()})

    resolver = CommandResolver(
        (_selection_spec(),),
        capabilities=CapabilityReport(can_select_text_range=True),
        context_slot_resolver=slot_resolver,
    )

    result = resolver.resolve("select player count", "utt", ContextSnapshot())

    assert result.rejection_reason == "context_unavailable"
    assert result.rejection_details == "reliable active window is unavailable"
    assert calls == 0
    assert result.plan is None


def test_rejection_details_are_bounded_once_in_python_characters() -> None:
    exact = "é" * REJECTION_DETAILS_MAX_CHARS
    over = "é" * (REJECTION_DETAILS_MAX_CHARS + 1)

    exact_resolution = TextResolution((), None, rejection_details=exact)
    over_failure = SlotResolutionFailure("context_unavailable", over)
    over_resolution = TextResolution(
        (),
        None,
        rejection_details=over_failure.details,
    )

    assert exact_resolution.rejection_details == exact
    assert len(over_failure.details) == REJECTION_DETAILS_MAX_CHARS
    assert over_failure.details.endswith(REJECTION_DETAILS_TRUNCATION_SUFFIX)
    assert over_resolution.rejection_details == over_failure.details


def _activation_spec() -> CommandSpec:
    return CommandSpec(
        id="window.switch",
        spoken_patterns=("switch to <target>",),
        slots={"target": SlotSpec("target", "open_window")},
        steps=(ActivateWindowStep("target"),),
        auto_release=False,
        window_precondition=False,
    )


def _selection_spec() -> CommandSpec:
    return CommandSpec(
        id="text.select",
        spoken_patterns=("select <phrase>",),
        slots={"phrase": SlotSpec("phrase", "document_text")},
        steps=(SelectTextRangeStep("phrase"),),
        auto_release=False,
    )


def _snapshot() -> ContextSnapshot:
    info = WindowInfo(
        ref=ACTIVE_REF,
        title="Voice Muffin",
        app_name="Code",
        is_active=True,
        is_visible=True,
    )
    return ContextSnapshot(
        snapshot_id="snapshot",
        windows=WindowCatalog(active_window=ACTIVE_REF, windows=(info,)),
        document=DocumentContext(
            full_text="alpha player count omega",
            full_text_available=True,
        ),
        capabilities=CapabilityReport(
            can_list_windows=True,
            can_get_full_document_text=True,
        ),
    )


def _window_target() -> ResolvedWindowTarget:
    return ResolvedWindowTarget(
        ACTIVE_REF,
        "Voice Muffin",
        "Code",
        100,
        ("code",),
    )


def _text_target() -> ResolvedTextTarget:
    return ResolvedTextTarget(
        "player count",
        "document",
        6,
        18,
        "alpha ",
        " omega",
        0,
        1,
        ElementRef("test", "editor"),
    )
