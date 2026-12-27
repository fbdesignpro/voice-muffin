# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace
from typing import TypeVar

import pytest

from tests.m18_helpers import GENERATION, render_case
from tests.test_command_session_m19 import (
    DeterministicLiveBackend,
    _simulated_backend,
)
from tests.test_command_session_m19 import _run as _run_session
from tests.test_mixed_programs import config, navigation_specs
from voice_muffin.commands.model import (
    ActionPlan,
    CommandSpec,
    OpSelectText,
    SelectTextRangeStep,
    SlotSpec,
)
from voice_muffin.context.model import (
    ContextQuality,
    ElementRef,
    PlatformContext,
    QuoteRole,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.context.state_store import (
    PreparedStateCommit,
    StatePrepareRejected,
    StateStore,
    UtteranceStateTransaction,
)
from voice_muffin.core.config import AppConfig
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.insertion.context_view import EffectiveInsertionContext
from voice_muffin.insertion.policy import insertion_policy_from_data
from voice_muffin.platform.base import EffectEvidence, ExecutionResult
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.runtime.dictation_context import (
    DictationContextCandidate,
    DictationContextChain,
    DictationInputCounts,
    resolve_dictation_context,
)
from voice_muffin.runtime.events import (
    ContextStatusChanged,
    DictationContinuity,
    EffectiveInsertionContextResolved,
    ExecutionObservationCaptured,
    MixedTextConsumed,
    PlanExecuted,
    RuntimeEvent,
    UtteranceOutcome,
    UtteranceTimingLedger,
)
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.mixed_text import PreparedMixedTextApplication, RecordingMixedTextConsumer
from voice_muffin.runtime.session import CommandSession
from voice_muffin.transcription.model import (
    CapitalizationOutcome,
    TextInsertionProposal,
    TextRenderRequest,
)
from voice_muffin.transcription.renderer import TextRenderer

_EventT = TypeVar("_EventT")


def _run(
    session: CommandSession,
    utterance_id: str,
    text: str,
) -> tuple[object, list[RuntimeEvent]]:
    return _run_session(
        session,
        utterance_id,
        text,
        diagnostic=True,
    )


class ContinuityInvalidationSource:
    def __init__(self) -> None:
        self._counts = {
            "foreground": 0,
            "keyboard": 0,
            "mouse_button": 0,
            "mouse_wheel": 0,
        }
        self._running = True

    def generation(self) -> int:
        return sum(self._counts.values())

    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def is_running(self) -> bool:
        return self._running

    def increment(self, source: str) -> None:
        self._counts[source] += 1

    def stop(self, deadline_monotonic: float | None = None) -> None:
        del deadline_monotonic
        self._running = False


class LeaseChangingStore(StateStore):
    def __init__(
        self,
        source: ContinuityInvalidationSource,
    ) -> None:
        super().__init__()
        self.source = source
        self.change_after_next_prepare = False

    def prepare_utterance_result(
        self,
        *,
        transaction: UtteranceStateTransaction,
        **kwargs: object,
    ) -> PreparedStateCommit | StatePrepareRejected:
        prepared = super().prepare_utterance_result(
            transaction=transaction,
            **kwargs,
        )
        if self.change_after_next_prepare:
            self.change_after_next_prepare = False
            self.source.increment("keyboard")
        return prepared


class ContinuitySelectionBackend(DeterministicLiveBackend):
    def __init__(self) -> None:
        super().__init__()
        capabilities = replace(
            self._backend_info.capabilities,
            can_select_text_range=True,
        )
        self._backend_info = replace(
            self._backend_info,
            capabilities=capabilities,
        )
        self.platform_context = replace(
            self.platform_context,
            capabilities=capabilities,
        )
        self.selection_result: ExecutionResult | None = None
        self.selection_calls = 0

    def execute(
        self,
        plan: ActionPlan,
        cancel=None,  # type: ignore[no-untyped-def]
    ) -> ExecutionResult:
        if len(plan.ops) == 1 and isinstance(plan.ops[0], OpSelectText):
            self.selection_calls += 1
            if self.selection_result is not None:
                self.plans.append(plan)
                return self.selection_result
        return super().execute(plan, cancel=cancel)


def _app_rule_context() -> EffectiveInsertionContext:
    context = render_case().insertion_context
    return replace(
        context,
        left_text="",
        right_text="",
        left_edge="document_edge",
        right_edge="document_edge",
        left_context_source="app_rule",
        right_context_source="app_rule",
        left_text_reaches_document_start=True,
        right_text_reaches_document_end=True,
        left_object_barrier_applied=False,
        right_object_barrier_applied=False,
        replacing_selection=False,
    )


def test_app_rule_context_seeds_fresh_target_without_a_chain() -> None:
    context = _app_rule_context()
    counts = DictationInputCounts(0, 0, 0)

    resolved, resolution = resolve_dictation_context(
        context,
        smart_policy=True,
        selection_available=True,
        candidate=DictationContextCandidate(
            enabled=True,
            monitor_running=True,
            current_counts=counts,
            chain=None,
        ),
    )

    assert resolved is context
    assert resolution.mode == "app_rule_seed"
    assert resolution.reason == "no_chain"
    assert resolution.seed_eligible
    assert not resolution.used_chain


def test_valid_chain_wins_over_app_rule_fresh_entry_context() -> None:
    context = _app_rule_context()
    counts = DictationInputCounts(2, 3, 4)
    chain = DictationContextChain.seed(
        rendered_text="Hello",
        window_ref=context.final_target.active_window,
        element_ref=context.final_target.focus_element,
        input_counts=counts,
        source_utterance_id="first",
    )

    resolved, resolution = resolve_dictation_context(
        context,
        smart_policy=True,
        selection_available=True,
        candidate=DictationContextCandidate(
            enabled=True,
            monitor_running=True,
            current_counts=counts,
            chain=chain,
        ),
    )

    assert resolution.mode == "inferred_left"
    assert resolution.reason == "chain_valid"
    assert resolution.used_chain
    assert resolved.left_text == "Hello"
    assert resolved.left_edge == "contiguous"
    assert resolved.left_context_source == "dictation_continuity"
    assert not resolved.left_text_reaches_document_start
    assert resolved.right_text == ""
    assert resolved.right_edge == "document_edge"
    assert resolved.right_context_source == "app_rule"
    assert resolved.right_text_reaches_document_end


@pytest.mark.parametrize(
    ("change", "expected_reason"),
    [
        ("preceding_effect", "preceding_voice_muffin_effect"),
        ("foreground", "external_foreground_changed"),
        ("keyboard", "external_keyboard_changed"),
        ("mouse_button", "external_mouse_button_changed"),
        ("focused_element", "focused_element_changed"),
    ],
)
def test_app_rule_context_restarts_fresh_after_continuity_invalidation(
    change: str,
    expected_reason: str,
) -> None:
    context = _app_rule_context()
    counts = DictationInputCounts(0, 0, 0)
    chain = DictationContextChain.seed(
        rendered_text="Hello",
        window_ref=context.final_target.active_window,
        element_ref=context.final_target.focus_element,
        input_counts=counts,
        source_utterance_id="first",
    )
    candidate = DictationContextCandidate(
        enabled=True,
        monitor_running=True,
        current_counts=counts,
        chain=chain,
    )
    resolved_context = context
    if change == "preceding_effect":
        candidate = replace(candidate, had_preceding_effects=True)
    elif change == "focused_element":
        resolved_context = replace(
            context,
            final_target=replace(
                context.final_target,
                focus_element=ElementRef("m18", "other-focus"),
            ),
        )
    else:
        changed_counts = {
            "foreground": DictationInputCounts(1, 0, 0),
            "keyboard": DictationInputCounts(0, 1, 0),
            "mouse_button": DictationInputCounts(0, 0, 1),
        }
        candidate = replace(
            candidate,
            current_counts=changed_counts[change],
        )

    _, resolution = resolve_dictation_context(
        resolved_context,
        smart_policy=True,
        selection_available=True,
        candidate=candidate,
    )

    assert resolution.mode == "app_rule_seed"
    assert resolution.reason == expected_reason
    assert resolution.seed_eligible


def test_state_machine_seeds_exact_then_exposes_only_inferred_left() -> None:
    case = render_case()
    context = replace(
        case.insertion_context,
        left_text="",
        right_text="",
        left_edge="unknown",
        right_edge="unknown",
        left_context_source="unavailable",
        right_context_source="unavailable",
    )
    counts = DictationInputCounts(0, 0, 0)
    initial = DictationContextCandidate(
        enabled=True,
        monitor_running=True,
        current_counts=counts,
        chain=None,
    )

    exact_context, exact = resolve_dictation_context(
        context,
        smart_policy=True,
        selection_available=True,
        candidate=initial,
    )

    assert exact.mode == "exact_seed"
    assert exact.reason == "no_chain"
    assert exact.seed_eligible
    assert context.left_text_reaches_document_start
    assert context.right_text_reaches_document_end
    assert exact_context == replace(
        context,
        left_text_reaches_document_start=False,
        right_text_reaches_document_end=False,
    )

    chain = DictationContextChain.seed(
        rendered_text="hello",
        window_ref=context.final_target.active_window,
        element_ref=context.final_target.focus_element,
        input_counts=counts,
        source_utterance_id="first",
    )
    inferred_context, inferred = resolve_dictation_context(
        context,
        smart_policy=True,
        selection_available=True,
        candidate=replace(initial, chain=chain),
    )

    assert inferred.mode == "inferred_left"
    assert inferred.target_match == "element"
    assert inferred_context.left_text == "hello"
    assert inferred_context.left_edge == "contiguous"
    assert inferred_context.left_context_source == "dictation_continuity"
    assert not inferred_context.left_text_reaches_document_start
    assert inferred_context.right_text == ""
    assert inferred_context.right_edge == "unknown"
    assert inferred_context.right_context_source == "unavailable"
    assert not inferred_context.right_text_reaches_document_end


@pytest.mark.parametrize(
    ("quote_role", "expected", "rule_id"),
    [
        (None, " next", "spacing.ambiguous_quote_boundary"),
        ("opening", "next", "spacing.no_boundary_required"),
        ("closing", " next", "spacing.smart_word_boundary"),
    ],
)
def test_quote_intent_in_continuity_tail_controls_boundary(
    quote_role: QuoteRole | None,
    expected: str,
    rule_id: str,
) -> None:
    case = render_case(payload_text="next")
    context = replace(
        case.insertion_context,
        left_text="",
        right_text="",
        left_edge="unknown",
        right_edge="unknown",
        left_context_source="unavailable",
        right_context_source="unavailable",
    )
    counts = DictationInputCounts(0, 0, 0)
    chain = DictationContextChain.seed(
        rendered_text='"',
        trailing_quote_role=quote_role,
        window_ref=context.final_target.active_window,
        element_ref=context.final_target.focus_element,
        input_counts=counts,
        source_utterance_id="first",
    )
    inferred_context, resolution = resolve_dictation_context(
        context,
        smart_policy=True,
        selection_available=True,
        candidate=DictationContextCandidate(
            enabled=True,
            monitor_running=True,
            current_counts=counts,
            chain=chain,
        ),
    )

    rendered = TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=case.plan,
            directive_transition=case.transition,
            insertion_policy=case.policy,
            guidelines=case.guidelines,
            insertion_context=inferred_context,
            configuration_generation=GENERATION,
        )
    )

    assert resolution.mode == "inferred_left"
    assert not inferred_context.left_text_reaches_document_start
    assert inferred_context.left_quote_role == quote_role
    assert isinstance(rendered, TextInsertionProposal)
    assert rendered.rendered_text == expected
    assert rendered.boundary_decisions[0].rule_id == rule_id


@pytest.mark.parametrize(
    "change",
    ["none", "keyboard", "window", "focus", "text", "selection", "effect", "disabled"],
)
def test_captured_quote_intent_requires_matching_text_target_and_lease(change: str) -> None:
    case = render_case(left_text='remembered"', left_edge="contiguous")
    context = case.insertion_context
    counts = DictationInputCounts(0, 0, 0)
    chain = DictationContextChain.seed(
        rendered_text='remembered"',
        trailing_quote_role="opening",
        window_ref=context.final_target.active_window,
        element_ref=context.final_target.focus_element,
        input_counts=counts,
        source_utterance_id="quote",
    )
    if change == "window":
        chain = replace(chain, window_ref=WindowRef("test", "different"))
    elif change == "focus":
        chain = replace(chain, element_ref=ElementRef("test", "different"))
    elif change == "text":
        context = replace(context, left_text='different"')
    elif change == "selection":
        context = replace(context, replacing_selection=True)

    resolved, resolution = resolve_dictation_context(
        context,
        smart_policy=True,
        selection_available=True,
        candidate=DictationContextCandidate(
            enabled=change != "disabled",
            monitor_running=True,
            current_counts=DictationInputCounts(0, 1, 0) if change == "keyboard" else counts,
            chain=chain,
            had_preceding_effects=change == "effect",
        ),
    )

    assert resolved.left_text == context.left_text
    assert resolution.mode == "captured"
    assert resolved.left_quote_role == ("opening" if change == "none" else None)
    assert resolution.used_chain == (change == "none")


def test_failed_left_range_is_unavailable_and_exact_seed_ignores_right() -> None:
    case = render_case(
        left_text="untrusted",
        right_text="captured right",
        left_edge="contiguous",
        right_edge="contiguous",
        quality=ContextQuality(
            unavailable_fields=("surrounding_text.before",)
        ),
    )
    context = case.insertion_context

    exact_context, resolution = resolve_dictation_context(
        context,
        smart_policy=True,
        selection_available=True,
        candidate=DictationContextCandidate(
            enabled=True,
            monitor_running=True,
            current_counts=DictationInputCounts(0, 0, 0),
            chain=None,
        ),
    )

    assert context.left_context_source == "unavailable"
    assert context.left_text == "untrusted"
    assert context.right_context_source == "captured"
    assert context.right_text == "captured right"
    assert resolution.mode == "exact_seed"
    assert exact_context.left_context_source == "unavailable"
    assert exact_context.right_context_source == "unavailable"
    assert exact_context.left_text == exact_context.right_text == ""
    assert exact_context.left_edge == exact_context.right_edge == "unknown"


def test_captured_context_standby_seed_obeys_existing_safety_gates() -> None:
    case = render_case(
        left_text="captured",
        left_edge="contiguous",
    )
    candidate = DictationContextCandidate(
        enabled=True,
        monitor_running=True,
        current_counts=DictationInputCounts(0, 0, 0),
        chain=None,
    )

    _, eligible = resolve_dictation_context(
        case.insertion_context,
        smart_policy=True,
        selection_available=True,
        candidate=candidate,
    )
    _, exact_policy = resolve_dictation_context(
        case.insertion_context,
        smart_policy=False,
        selection_available=True,
        candidate=candidate,
    )
    _, selection_unavailable = resolve_dictation_context(
        case.insertion_context,
        smart_policy=True,
        selection_available=False,
        candidate=candidate,
    )
    _, preceding_effect = resolve_dictation_context(
        case.insertion_context,
        smart_policy=True,
        selection_available=True,
        candidate=replace(candidate, had_preceding_effects=True),
    )
    _, fallback_disabled = resolve_dictation_context(
        case.insertion_context,
        smart_policy=True,
        selection_available=True,
        candidate=replace(candidate, enabled=False),
    )

    assert eligible.mode == "captured"
    assert eligible.seed_eligible
    assert not eligible.selection_unavailable
    assert not exact_policy.seed_eligible
    # M124: an unknown selection state is recorded, never a seed gate.
    assert selection_unavailable.seed_eligible
    assert selection_unavailable.selection_unavailable
    assert not preceding_effect.seed_eligible
    assert not fallback_disabled.seed_eligible


def test_state_machine_restarts_for_focus_input_and_selection_changes() -> None:
    case = render_case()
    context = replace(
        case.insertion_context,
        left_text="",
        right_text="",
        left_edge="unknown",
        right_edge="unknown",
        left_context_source="unavailable",
        right_context_source="unavailable",
    )
    counts = DictationInputCounts(2, 3, 4)
    chain = DictationContextChain.seed(
        rendered_text="hello",
        window_ref=context.final_target.active_window,
        element_ref=context.final_target.focus_element,
        input_counts=counts,
        source_utterance_id="first",
    )
    candidate = DictationContextCandidate(
        enabled=True,
        monitor_running=True,
        current_counts=counts,
        chain=chain,
    )

    changed_target = replace(
        context,
        final_target=replace(
            context.final_target,
            focus_element=ElementRef("m18", "other-focus"),
        ),
    )
    _, focus_resolution = resolve_dictation_context(
        changed_target,
        smart_policy=True,
        selection_available=True,
        candidate=candidate,
    )
    input_resolutions = {}
    for counter, reason in (
        ("foreground", "external_foreground_changed"),
        ("keyboard", "external_keyboard_changed"),
        ("mouse_button", "external_mouse_button_changed"),
    ):
        _, input_resolutions[counter] = resolve_dictation_context(
            context,
            smart_policy=True,
            selection_available=True,
            candidate=replace(
                candidate,
                current_counts=replace(
                    counts,
                    **{counter: getattr(counts, counter) + 1},
                ),
            ),
        )
    _, selection_resolution = resolve_dictation_context(
        context,
        smart_policy=True,
        selection_available=False,
        candidate=candidate,
    )
    replacement_context = replace(
        context,
        replacing_selection=True,
    )
    _, replacement_resolution = resolve_dictation_context(
        replacement_context,
        smart_policy=True,
        selection_available=True,
        candidate=candidate,
    )
    other_window = WindowRef("m18", "other-window")
    changed_window = replace(
        context,
        final_target=replace(
            context.final_target,
            active_window=other_window,
            focus_owner_window=other_window,
        ),
    )
    _, window_resolution = resolve_dictation_context(
        changed_window,
        smart_policy=True,
        selection_available=True,
        candidate=candidate,
    )

    assert (focus_resolution.mode, focus_resolution.reason) == (
        "exact_seed",
        "focused_element_changed",
    )
    assert {
        counter: (resolution.mode, resolution.reason)
        for counter, resolution in input_resolutions.items()
    } == {
        "foreground": (
            "exact_seed",
            "external_foreground_changed",
        ),
        "keyboard": (
            "exact_seed",
            "external_keyboard_changed",
        ),
        "mouse_button": (
            "exact_seed",
            "external_mouse_button_changed",
        ),
    }
    # M124: with the lease intact the counters prove no user-made selection.
    assert (selection_resolution.mode, selection_resolution.reason) == (
        "inferred_left",
        "chain_valid",
    )
    assert selection_resolution.seed_eligible
    assert selection_resolution.selection_unavailable
    assert not replacement_resolution.selection_unavailable
    assert (replacement_resolution.mode, replacement_resolution.reason) == (
        "exact",
        "selection_replacement",
    )
    assert (window_resolution.mode, window_resolution.reason) == (
        "exact_seed",
        "active_window_changed",
    )


def test_chain_tail_is_cumulative_and_bounded() -> None:
    case = render_case()
    target = case.insertion_context.final_target
    counts = DictationInputCounts(0, 0, 0)
    chain = DictationContextChain.seed(
        rendered_text="a" * 200,
        window_ref=target.active_window,
        element_ref=target.focus_element,
        input_counts=counts,
        source_utterance_id="first",
    ).extend(
        rendered_text="b" * 100,
        element_ref=target.focus_element,
        input_counts=counts,
        source_utterance_id="second",
    )

    assert len(chain.tail) == 256
    assert chain.tail == ("a" * 156 + "b" * 100)


def test_inferred_renderer_uses_spacing_capitalization_and_provenance() -> None:
    case = render_case(payload_text="next sentence")
    context = replace(
        case.insertion_context,
        left_text="hello.",
        right_text="",
        left_edge="contiguous",
        right_edge="unknown",
        left_context_source="dictation_continuity",
        right_context_source="unavailable",
    )

    rendered = TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=case.plan,
            directive_transition=case.transition,
            insertion_policy=case.policy,
            guidelines=case.guidelines,
            insertion_context=context,
            configuration_generation=GENERATION,
        )
    )

    assert isinstance(rendered, TextInsertionProposal)
    assert rendered.rendered_text == " Next sentence"
    assert rendered.boundary_decisions[0].context_provenance == (
        "endpoint:dictation_continuity:contiguous"
    )


def test_app_rule_document_start_does_not_override_exact_policy() -> None:
    case = render_case(app="windowsterminal")
    context = replace(
        case.insertion_context,
        left_text="",
        right_text="",
        left_edge="document_edge",
        right_edge="document_edge",
        left_context_source="app_rule",
        right_context_source="app_rule",
        left_text_reaches_document_start=True,
        right_text_reaches_document_end=True,
    )

    rendered = TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=case.plan,
            directive_transition=case.transition,
            insertion_policy=case.policy,
            guidelines=case.guidelines,
            insertion_context=context,
            configuration_generation=GENERATION,
        )
    )

    assert case.policy.name == "exact"
    assert isinstance(rendered, TextInsertionProposal)
    assert rendered.rendered_text == "hello"
    assert not any(
        transform.transform_id.startswith("capitalize_initial:")
        for transform in rendered.applied_transforms
    )


def test_disabled_sentence_initial_caps_honors_app_rule_document_start() -> None:
    case = render_case()
    context = replace(
        case.insertion_context,
        left_context_source="app_rule",
        right_context_source="app_rule",
    )
    guidelines = replace(
        case.guidelines,
        values=replace(
            case.guidelines.values,
            capitalization=replace(
                case.guidelines.values.capitalization,
                sentence_initial_caps=False,
            ),
        ),
    )

    rendered = TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=case.plan,
            directive_transition=case.transition,
            insertion_policy=case.policy,
            guidelines=guidelines,
            insertion_context=context,
            configuration_generation=GENERATION,
        )
    )

    assert isinstance(rendered, TextInsertionProposal)
    assert rendered.rendered_text == "hello"


def test_live_sheets_fresh_entry_then_same_cell_continuation() -> None:
    session, backend, _ = _sheets_session()

    _, first_events = _run(session, "first", "hello")
    _, second_events = _run(session, "second", "there")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "Hello",
        " there",
    ]
    first = _one(first_events, DictationContinuity)
    second = _one(second_events, DictationContinuity)
    assert (first.mode, first.reason, first.update, first.rendered) == (
        "app_rule_seed",
        "no_chain",
        "seeded",
        "Hello",
    )
    assert first.tail_after == "Hello"
    assert (
        second.mode,
        second.reason,
        second.update,
        second.effective_left,
        second.rendered,
    ) == (
        "inferred_left",
        "chain_valid",
        "extended",
        "Hello",
        " there",
    )
    assert second.tail_after == "Hello there"
    first_context = _one(first_events, EffectiveInsertionContextResolved)
    second_context = _one(second_events, EffectiveInsertionContextResolved)
    assert (
        first_context.source,
        first_context.left_context_source,
        first_context.right_context_source,
        first_context.left_text,
        first_context.right_text,
    ) == ("endpoint", "app_rule", "app_rule", "", "")
    assert first_context.left_text_reaches_document_start
    assert first_context.right_text_reaches_document_end
    assert second_context.left_context_source == "dictation_continuity"
    assert second_context.left_text == "Hello"
    first_mixed = _one(first_events, MixedTextConsumed)
    second_mixed = _one(second_events, MixedTextConsumed)
    assert "capitalize_initial:en-us-baseline" in first_mixed.text_transform_ids
    assert first_mixed.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "changed",
            "document_start",
            origin_id="en-us-baseline",
        ),
    )
    assert (
        "capitalize_initial:en-us-baseline"
        not in second_mixed.text_transform_ids
    )
    assert second_mixed.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "continuation",
        ),
    )


def test_live_sheets_sentence_continuation_capitalizes_after_period() -> None:
    session, backend, _ = _sheets_session()

    _run(session, "first", "hello period")
    _, events = _run(session, "second", "there")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "Hello.",
        " There",
    ]
    continuity = _one(events, DictationContinuity)
    assert continuity.mode == "inferred_left"
    assert continuity.tail_after == "Hello. There"
    assert "capitalize_initial:en-us-baseline" in _one(
        events,
        MixedTextConsumed,
    ).text_transform_ids


def test_live_sheets_external_input_restarts_fresh_cell_capitalization() -> None:
    session, backend, source = _sheets_session()
    _run(session, "first", "hello")
    source.increment("mouse_button")

    _, events = _run(session, "new-cell", "there")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "Hello",
        "There",
    ]
    continuity = _one(events, DictationContinuity)
    assert (continuity.mode, continuity.reason, continuity.update) == (
        "app_rule_seed",
        "external_mouse_button_changed",
        "seeded",
    )
    assert "capitalize_initial:en-us-baseline" in _one(
        events,
        MixedTextConsumed,
    ).text_transform_ids


def test_live_sheets_no_caps_directive_overrides_fresh_entry_capitalization() -> None:
    session, backend, _ = _sheets_session()

    _, events = _run(session, "no-caps", "no caps hello")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == ["hello"]
    assert _one(events, DictationContinuity).mode == "app_rule_seed"
    assert "capitalize_token:no_caps_next" in _one(
        events,
        MixedTextConsumed,
    ).text_transform_ids


def test_live_sheets_cap_directive_stays_capitalized_on_fresh_entry() -> None:
    session, backend, _ = _sheets_session()

    _, events = _run(session, "cap", "cap hello")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == ["Hello"]
    assert _one(events, DictationContinuity).mode == "app_rule_seed"


def test_live_sheets_post_command_observation_uses_fresh_entry_semantics() -> None:
    session, backend, _ = _sheets_session()

    outcome, events = _run(session, "move-then-type", "up two no space hello")

    assert getattr(outcome, "status", None) == "success"
    assert [op.text for op in backend.ops if hasattr(op, "text")] == ["Hello"]
    observation = _one(events, ExecutionObservationCaptured)
    assert observation.status == "captured"
    assert [hint.id for hint in observation.hints] == [
        "gridcell_keyboard_editable",
        "gridcell_fresh_entry",
    ]
    continuity = _one(events, DictationContinuity)
    assert (continuity.mode, continuity.reason, continuity.update) == (
        "app_rule_seed",
        "preceding_voice_muffin_effect",
        "seeded",
    )
    mixed = _one(events, MixedTextConsumed)
    effective = _one(events, EffectiveInsertionContextResolved)
    assert effective.source == "execution_observation"
    assert effective.left_context_source == "app_rule"
    assert effective.right_context_source == "app_rule"
    assert mixed.execution_observation_present
    assert mixed.text_delivery_status == "complete"
    assert "capitalize_initial:en-us-baseline" in mixed.text_transform_ids


def test_live_degraded_dictation_seeds_then_extends_spacing() -> None:
    session, backend, _ = _session()

    _, first_events = _run(session, "first", "hello")
    _, second_events = _run(session, "second", "world")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "hello",
        " world",
    ]
    first = _one(first_events, DictationContinuity)
    second = _one(second_events, DictationContinuity)
    assert (first.mode, first.update, first.rendered) == (
        "exact_seed",
        "seeded",
        "hello",
    )
    assert first.tail_after == "hello"
    assert (second.mode, second.update, second.target_match) == (
        "inferred_left",
        "extended",
        "element",
    )
    assert second.effective_left == "hello"
    assert second.rendered == " world"
    assert second.tail_after == "hello world"
    assert second_events[-4] is second
    assert isinstance(second_events[-3], UtteranceTimingLedger)
    assert isinstance(second_events[-2], UtteranceOutcome)
    # The extended chain publishes one session-scoped status notice after the outcome.
    notice = second_events[-1]
    assert isinstance(notice, ContextStatusChanged)
    assert (notice.source, notice.utterance_id) == ("continuity", "")


def test_live_failed_directional_ranges_seed_then_extend() -> None:
    session, backend, _ = _session()
    backend.platform_context = replace(
        backend.platform_context,
        surrounding_text=SurroundingTextContext(),
        quality=ContextQuality(
            unavailable_fields=(
                "surrounding_text.before",
                "surrounding_text.after",
            )
        ),
    )

    _, first_events = _run(session, "first", "hello")
    _, second_events = _run(session, "second", "world")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "hello",
        " world",
    ]
    first = _one(first_events, DictationContinuity)
    second = _one(second_events, DictationContinuity)
    assert (first.mode, first.update, first.reason) == (
        "exact_seed",
        "seeded",
        "no_chain",
    )
    assert (second.mode, second.update, second.effective_left) == (
        "inferred_left",
        "extended",
        "hello",
    )


def test_live_sentence_punctuation_capitalizes_next_dictation() -> None:
    session, backend, _ = _session()

    _run(session, "first", "hello period")
    _, events = _run(session, "second", "next sentence")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "hello.",
        " Next sentence",
    ]
    continuity = _one(events, DictationContinuity)
    assert continuity.tail_after == "hello. Next sentence"


@pytest.mark.parametrize("context_mode", ["unavailable", "captured", "app_rule"])
@pytest.mark.parametrize(
    ("phrases", "expected", "quote_roles"),
    [
        (
            ("open quote", "fuel drinker close quote", "next"),
            ('"', 'fuel drinker"', " next"),
            ("opening", "closing", None),
        ),
        (
            ("open quote", "fuel drinker", "close quote", "next"),
            ('"', "fuel drinker", '"', " next"),
            ("opening", None, "closing", None),
        ),
    ],
)
def test_live_quote_intent_survives_separate_dictations(
    context_mode: str,
    phrases: tuple[str, ...],
    expected: tuple[str, ...],
    quote_roles: tuple[QuoteRole | None, ...],
) -> None:
    session, backend, _ = _sheets_session() if context_mode == "app_rule" else _session()
    delivered = ""
    previous_role = None
    for index, (phrase, rendered, role) in enumerate(
        zip(phrases, expected, quote_roles, strict=True)
    ):
        if context_mode == "captured":
            backend.platform_context = replace(
                backend.platform_context,
                surrounding_text=SurroundingTextContext(
                    before=delivered,
                    before_edge="contiguous" if delivered else "document_edge",
                    after_edge="document_edge",
                ),
            )
        _, events = _run(session, f"quote-{index}", phrase)
        effective = _one(events, EffectiveInsertionContextResolved)
        continuity = _one(events, DictationContinuity)
        assert effective.left_quote_role == previous_role
        assert continuity.rendered == rendered
        assert session.dictation_context_chain is not None
        assert session.dictation_context_chain.trailing_quote_role == role
        if previous_role is not None:
            assert f"left_quote_role={previous_role}" in _format_event(effective)
            boundary = _one(events, MixedTextConsumed).boundary_decisions[0]
            assert boundary == (
                "left",
                "no_change" if previous_role == "opening" else "insert",
                "spacing.no_boundary_required"
                if previous_role == "opening"
                else "spacing.smart_word_boundary",
            )
        delivered += rendered
        previous_role = role

    assert [op.text for op in backend.ops if hasattr(op, "text")] == list(expected)
    assert delivered == '"fuel drinker" next'


def test_directive_only_dictation_preserves_open_quote_intent() -> None:
    session, backend, _ = _session()
    _run(session, "quote", "open quote")
    chain = session.dictation_context_chain
    assert chain is not None
    assert chain.trailing_quote_role == "opening"

    _run(session, "directive", "caps on")

    assert session.dictation_context_chain is chain
    _, events = _run(session, "word", "hello")
    assert _one(events, EffectiveInsertionContextResolved).left_quote_role == "opening"
    assert [op.text for op in backend.ops if hasattr(op, "text")] == ['"', "Hello"]


@pytest.mark.parametrize("context_mode", ["unavailable", "captured"])
def test_stale_quote_intent_is_discarded_before_delivery(context_mode: str) -> None:
    source = ContinuityInvalidationSource()
    store = LeaseChangingStore(source)
    session, backend, _ = _session(source=source, store=store)
    _run(session, "quote", "close quote")
    if context_mode == "captured":
        backend.platform_context = replace(
            backend.platform_context,
            surrounding_text=SurroundingTextContext(
                before='"',
                before_edge="contiguous",
                after_edge="document_edge",
            ),
        )
    store.change_after_next_prepare = True

    _, events = _run(session, "word", "hello")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == ['"', "hello"]
    effective = _one(events, EffectiveInsertionContextResolved)
    assert effective.left_quote_role is None
    assert effective.left_context_source == "unavailable"
    assert effective.resolution_reason == "lease_changed_after_state_prepare"
    assert session.dictation_context_chain is None


def test_captured_close_quote_bridges_the_next_failed_context_capture() -> None:
    session, backend, _ = _session()
    backend.platform_context = replace(
        backend.platform_context,
        surrounding_text=SurroundingTextContext(
            before="",
            after="",
            before_edge="document_edge",
            after_edge="document_edge",
        ),
        quality=ContextQuality(),
    )

    _, hello_events = _run(session, "hello", "hello")
    backend.platform_context = replace(
        backend.platform_context,
        surrounding_text=SurroundingTextContext(
            before="Hello",
            after="",
            before_edge="contiguous",
            after_edge="document_edge",
        ),
    )
    _, quote_events = _run(session, "quote", "close quote")
    backend.platform_context = replace(
        backend.platform_context,
        surrounding_text=SurroundingTextContext(),
        quality=ContextQuality(
            unavailable_fields=(
                "surrounding_text.before",
                "surrounding_text.after",
            )
        ),
    )
    _, next_events = _run(session, "next", "what's up")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "Hello",
        '"',
        " what's up",
    ]
    hello = _one(hello_events, DictationContinuity)
    quote = _one(quote_events, DictationContinuity)
    continued = _one(next_events, DictationContinuity)
    assert (hello.mode, hello.update, hello.tail_after) == (
        "captured",
        "seeded",
        "Hello",
    )
    assert (quote.mode, quote.update, quote.tail_after) == (
        "captured",
        "seeded",
        '"',
    )
    assert (
        continued.mode,
        continued.update,
        continued.effective_left,
        continued.rendered,
    ) == (
        "inferred_left",
        "extended",
        '"',
        " what's up",
    )
    mixed = _one(next_events, MixedTextConsumed)
    assert mixed.boundary_decisions[0] == (
        "left",
        "insert",
        "spacing.smart_word_boundary",
    )
    assert _one(next_events, EffectiveInsertionContextResolved).left_quote_role == "closing"


def test_external_keyboard_restarts_exact_while_wheel_is_ignored() -> None:
    session, backend, source = _session()
    _run(session, "first", "hello")

    source.increment("mouse_wheel")
    _, wheel_events = _run(session, "wheel", "world")
    source.increment("keyboard")
    _, keyboard_events = _run(session, "keyboard", "again")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "hello",
        " world",
        "again",
    ]
    wheel = _one(wheel_events, DictationContinuity)
    keyboard = _one(keyboard_events, DictationContinuity)
    assert wheel.mode == "inferred_left"
    assert wheel.ignored_wheel_delta == 1
    assert (keyboard.mode, keyboard.update, keyboard.reason) == (
        "exact_seed",
        "seeded",
        "external_keyboard_changed",
    )
    assert keyboard.rendered == "again"


def test_missing_element_uses_same_window_fallback() -> None:
    session, backend, _ = _session()
    _run(session, "first", "hello")
    assert backend.platform_context.focus is not None
    backend.platform_context = replace(
        backend.platform_context,
        focus=replace(
            backend.platform_context.focus,
            element_ref=None,
        ),
    )

    _, events = _run(session, "second", "world")

    continuity = _one(events, DictationContinuity)
    assert continuity.mode == "inferred_left"
    assert continuity.target_match == "window_fallback"
    assert continuity.rendered == " world"


def test_captured_context_refreshes_standby_for_next_degraded_attempt() -> None:
    session, backend, _ = _session()
    backend.platform_context = replace(
        backend.platform_context,
        surrounding_text=SurroundingTextContext(
            before="authoritative",
            before_edge="contiguous",
            after_edge="document_edge",
        ),
    )

    _, captured_events = _run(session, "captured", "context")
    backend.platform_context = replace(
        backend.platform_context,
        surrounding_text=None,
    )
    _, degraded_events = _run(session, "degraded", "again")

    captured = _one(captured_events, DictationContinuity)
    degraded = _one(degraded_events, DictationContinuity)
    assert (captured.mode, captured.update, captured.tail_after) == (
        "captured",
        "seeded",
        " context",
    )
    assert (
        degraded.mode,
        degraded.update,
        degraded.effective_left,
        degraded.rendered,
    ) == (
        "inferred_left",
        "extended",
        " context",
        " again",
    )


def test_lease_change_after_state_prepare_selects_exact_variant() -> None:
    source = ContinuityInvalidationSource()
    store = LeaseChangingStore(source)
    session, backend, _ = _session(source=source, store=store)
    _run(session, "first", "hello")
    store.change_after_next_prepare = True

    _, events = _run(session, "second", "no space world")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "hello",
        "world",
    ]
    continuity = _one(events, DictationContinuity)
    assert (continuity.mode, continuity.update) == ("exact", "cleared")
    assert continuity.reason == "lease_changed_after_state_prepare"
    effective = _one(events, EffectiveInsertionContextResolved)
    assert effective.left_context_source == "unavailable"
    assert effective.left_text == ""
    assert effective.resolution_reason == "lease_changed_after_state_prepare"
    assert effective.continuity_unavailable_reason == "external_keyboard_changed"
    assert effective.continuity_source_utterance_id == "first"
    assert continuity.resolution_reason == effective.resolution_reason
    assert continuity.unavailable_reason == "external_keyboard_changed"
    assert effective.capture_diagnostics is not None
    assert effective.capture_diagnostics.source == "fresh"
    assert session.dictation_context_chain is None
    assert (
        session.state_store.snapshot()
        .voice_muffin.directive_state.suppress_next_boundary
    )


def test_stale_sheets_continuity_selects_fresh_app_rule_variant() -> None:
    source = ContinuityInvalidationSource()
    store = LeaseChangingStore(source)
    session, backend, _ = _sheets_session(source=source, store=store)
    _run(session, "first", "hello")
    store.change_after_next_prepare = True

    _, events = _run(session, "second", "there")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "Hello",
        "There",
    ]
    continuity = _one(events, DictationContinuity)
    assert (continuity.mode, continuity.update) == (
        "app_rule_seed",
        "cleared",
    )
    assert continuity.reason == "lease_changed_after_state_prepare"
    assert continuity.tail_after == ""
    effective = _one(events, EffectiveInsertionContextResolved)
    assert (
        effective.left_context_source,
        effective.right_context_source,
        effective.left_text,
        effective.right_text,
    ) == ("app_rule", "app_rule", "", "")
    assert session.dictation_context_chain is None
    assert "capitalize_initial:en-us-baseline" in _one(
        events,
        MixedTextConsumed,
    ).text_transform_ids


def test_partial_delivery_and_non_text_effect_clear_but_directive_does_not() -> None:
    session, backend, _ = _session()
    _run(session, "first", "hello")

    _run(session, "directive", "caps on")
    _, continued_events = _run(session, "continued", "world")
    assert _one(continued_events, DictationContinuity).mode == "inferred_left"

    backend.delivery = "partial"
    _, failed_events = _run(session, "failed", "again")
    failed = _one(failed_events, DictationContinuity)
    assert failed.update == "cleared"
    assert failed.reason.startswith("attempt_failed:")
    assert failed_events[-4] is failed
    assert isinstance(failed_events[-3], UtteranceTimingLedger)
    assert isinstance(failed_events[-2], UtteranceOutcome)
    cleared_notice = failed_events[-1]
    assert isinstance(cleared_notice, ContextStatusChanged)
    # The notice carries the retained clear reason, not a bare no_chain.
    assert cleared_notice.status.continuity_reason == failed.reason
    assert session.dictation_context_chain is None

    backend.delivery = "complete"
    _run(session, "restart", "fresh")
    assert session.dictation_context_chain is not None
    _run(session, "command", "up")
    assert session.dictation_context_chain is None


def test_successful_continuity_selection_clears_chain_and_zero_effect_preserves_it() -> None:
    successful, successful_backend, successful_source = _selection_session()
    _run(successful, "dictated-success", "hello")
    assert successful.dictation_context_chain is not None
    successful._generation.attach(successful_source)
    original_binding = successful._selection_continuity_binding_lease

    def bind_then_change_wheel(  # type: ignore[no-untyped-def]
        snapshot,
        *,
        had_preceding_effects=False,
    ):
        lease = original_binding(
            snapshot,
            had_preceding_effects=had_preceding_effects,
        )
        successful_source.increment("mouse_wheel")
        return lease

    successful._selection_continuity_binding_lease = bind_then_change_wheel  # type: ignore[method-assign]

    successful_outcome, _ = _run(
        successful,
        "selected-success",
        "select hello",
    )

    assert successful_outcome.status == "success"
    assert successful_backend.selection_calls == 1
    assert successful.dictation_context_chain is None

    refused, refused_backend, _ = _selection_session()
    _run(refused, "dictated-refusal", "hello")
    retained = refused.dictation_context_chain
    assert retained is not None
    refused_backend.selection_result = ExecutionResult(
        "precondition_failed",
        "injected zero-effect refusal",
        executed_ops=0,
        total_ops=1,
        effect_evidence=EffectEvidence.NOT_APPLICABLE,
    )

    refused_outcome, _ = _run(
        refused,
        "selected-refusal",
        "select hello",
    )

    assert refused_outcome.executed_ops == 0
    assert refused_backend.selection_calls == 1
    assert refused.dictation_context_chain is retained


@pytest.mark.parametrize(
    ("stale_kind", "expected_reason"),
    [
        ("chain", "continuity_stale_chain_identity"),
        ("source", "continuity_stale_source_utterance"),
        ("counters", "continuity_keyboard_counter_changed"),
    ],
)
def test_stale_selection_continuity_lease_rejects_before_backend(
    stale_kind: str,
    expected_reason: str,
) -> None:
    session, backend, source = _selection_session()
    _run(session, "dictated-stale", "hello")
    assert session.dictation_context_chain is not None
    original = session._selection_continuity_binding_lease

    def bind_then_stale(  # type: ignore[no-untyped-def]
        snapshot,
        *,
        had_preceding_effects=False,
    ):
        lease, reason = original(
            snapshot,
            had_preceding_effects=had_preceding_effects,
        )
        chain = session.dictation_context_chain
        assert lease is not None and reason is None and chain is not None
        if stale_kind == "chain":
            session._dictation_context_chain = replace(
                chain,
                chain_id=f"{chain.chain_id}:changed",
            )
        elif stale_kind == "source":
            session._dictation_context_chain = replace(
                chain,
                source_utterance_id="different-source",
            )
        else:
            source.increment("keyboard")
        return lease, reason

    session._selection_continuity_binding_lease = bind_then_stale  # type: ignore[method-assign]

    outcome, events = _run(session, "selected-stale", "select hello")

    assert outcome.executed_ops == 0
    assert backend.selection_calls == 0
    executed = _one(events, PlanExecuted)
    assert executed.status == "precondition_failed"
    assert expected_reason in executed.details
    assert "continuity_lease_failure_stage=session" in executed.details
    assert "input_emission_attempted=false" in executed.details


def test_monitor_unavailable_remains_exact_and_never_seeds() -> None:
    session, backend, source = _session()
    source.stop()

    _, first_events = _run(session, "first", "hello")
    _, second_events = _run(session, "second", "world")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "hello",
        "world",
    ]
    first = _one(first_events, DictationContinuity)
    second = _one(second_events, DictationContinuity)
    assert (first.mode, first.reason, first.update) == (
        "exact",
        "monitor_terminated",
        "none",
    )
    assert (second.mode, second.reason, second.update) == (
        "exact",
        "monitor_terminated",
        "none",
    )
    assert session.dictation_context_chain is None

    missing_session, _, _ = _session()
    missing_session._publish_invalidation_source(None)
    _, missing_events = _run(
        missing_session,
        "missing-monitor",
        "hello",
    )
    missing = _one(missing_events, DictationContinuity)
    assert (missing.mode, missing.reason, missing.update) == (
        "exact",
        "monitor_unavailable",
        "none",
    )


def test_unavailable_selection_seeds_and_exact_policy_never_seeds() -> None:
    selection_session, selection_backend, _ = _session()
    selection_backend.platform_context = replace(
        selection_backend.platform_context,
        selection=None,
    )

    _, selection_events = _run(
        selection_session,
        "selection",
        "hello",
    )

    selection = _one(selection_events, DictationContinuity)
    # M124: the delivered text is left of the caret whatever it replaced.
    assert (selection.mode, selection.reason, selection.update) == (
        "exact_seed",
        "no_chain",
        "seeded",
    )
    assert selection.selection_unavailable
    assert selection_session.dictation_context_chain is not None

    exact_config = replace(
        config(),
        insertion_policy=insertion_policy_from_data(
            {
                "schema_version": 1,
                "default": "smart",
                "rules": [
                    {
                        "id": "test-python-exact",
                        "when": {"document_language": "python"},
                        "use": "exact",
                    }
                ],
            }
        ),
    )
    exact_session, exact_backend, _ = _session(app_config=exact_config)
    _run(exact_session, "smart-seed", "seed")
    assert exact_session.dictation_context_chain is not None
    assert exact_backend.platform_context.document is not None
    exact_backend.platform_context = replace(
        exact_backend.platform_context,
        document=replace(
            exact_backend.platform_context.document,
            language_id="python",
        ),
    )

    _, first_events = _run(exact_session, "exact-first", "hello")
    _, second_events = _run(exact_session, "exact-second", "world")

    assert [op.text for op in exact_backend.ops if hasattr(op, "text")] == [
        "seed",
        "hello",
        "world",
    ]
    assert _one(first_events, DictationContinuity).mode == "exact"
    assert _one(first_events, DictationContinuity).reason == "policy_exact"
    assert _one(first_events, DictationContinuity).update == "cleared"
    assert _one(second_events, DictationContinuity).mode == "exact"
    assert exact_session.dictation_context_chain is None


def test_simulated_delivery_remains_exact_and_does_not_retain_chain() -> None:
    source = ContinuityInvalidationSource()
    backend = _simulated_backend()
    backend.platform_context = replace(
        backend.platform_context,
        surrounding_text=None,
    )
    app_config = config()
    session = CommandSession(
        app_config,
        navigation_specs(),
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(
            app_config,
            backend.info(),
        ),
        invalidation_source=source,
    )
    session._publish_invalidation_source(source)

    _, first_events = _run(session, "first", "hello")
    _, second_events = _run(session, "second", "world")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "hello",
        "world",
    ]
    first = _one(first_events, DictationContinuity)
    second = _one(second_events, DictationContinuity)
    assert (first.mode, first.reason) == (
        "exact",
        "execution_mode_not_live",
    )
    assert (second.mode, second.reason) == (
        "exact",
        "execution_mode_not_live",
    )
    assert session.dictation_context_chain is None


def test_simulated_sheets_preparation_uses_fresh_entry_rendering() -> None:
    source = ContinuityInvalidationSource()
    backend = _simulated_backend()
    _apply_sheets_gridcell(backend)
    app_config = config()
    session = CommandSession(
        app_config,
        navigation_specs(),
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(
            app_config,
            backend.info(),
        ),
        invalidation_source=source,
    )
    session._publish_invalidation_source(source)

    _, events = _run(session, "simulated-sheets", "hello")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == ["Hello"]
    continuity = _one(events, DictationContinuity)
    assert continuity.mode == "app_rule_seed"
    assert continuity.reason == "execution_mode_not_live"
    assert continuity.update == "none"
    assert session.dictation_context_chain is None


def test_recording_sheets_preparation_uses_same_fresh_entry_context() -> None:
    source = ContinuityInvalidationSource()
    backend = _simulated_backend()
    _apply_sheets_gridcell(backend)
    app_config = config()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )
    session = CommandSession(
        app_config,
        navigation_specs(),
        backend,
        mixed_text_consumer=consumer,
        invalidation_source=source,
    )
    session._publish_invalidation_source(source)

    _, events = _run(session, "recording-sheets", "hello")

    assert len(consumer.proposal_records) == 1
    record = consumer.proposal_records[0]
    assert record.insertion_context is not None
    assert record.insertion_context.left_context_source == "app_rule"
    assert record.insertion_context.right_context_source == "app_rule"
    assert isinstance(record.application, TextInsertionProposal)
    assert record.application.rendered_text == "Hello"
    consumed = _one(events, MixedTextConsumed)
    effective = _one(events, EffectiveInsertionContextResolved)
    assert effective.left_context_source == "app_rule"
    assert effective.right_context_source == "app_rule"
    assert consumed.execution_mode == "recording"
    assert consumed.consumed and not consumed.committed


def test_disabled_fallback_remains_exact_and_does_not_retain_chain() -> None:
    app_config = config()
    app_config = replace(
        app_config,
        insertion=replace(
            app_config.insertion,
            dictation_context_fallback=False,
        ),
        configuration_generation="",
    )
    session, backend, _ = _session(app_config=app_config)

    _, first_events = _run(session, "first", "hello")
    _, second_events = _run(session, "second", "world")

    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "hello",
        "world",
    ]
    assert (
        _one(first_events, DictationContinuity).reason
        == "fallback_disabled"
    )
    assert _one(second_events, DictationContinuity).mode == "exact"
    assert session.dictation_context_chain is None


def test_sensitive_retention_suppression_prevents_seeding() -> None:
    app_config = config()
    app_config = replace(
        app_config,
        debug=replace(
            app_config.debug,
            allow_sensitive_transcript_text=False,
        ),
        configuration_generation="",
    )
    session, _, _ = _session(app_config=app_config)

    _, events = _run(session, "private", "hello")

    continuity = _one(events, DictationContinuity)
    effective = _one(events, EffectiveInsertionContextResolved)
    assert (continuity.mode, continuity.update, continuity.reason) == (
        "exact_seed",
        "none",
        "suppressed_privacy",
    )
    assert continuity.tail_after == ""
    assert effective.text_redacted
    assert effective.left_text == effective.right_text == ""
    assert session.dictation_context_chain is None


def test_capture_loss_inference_and_recovery_keep_independent_provenance() -> None:
    session, backend, source = _session()
    captured = SurroundingTextContext(
        before="actual application text",
        before_edge="contiguous",
        after_edge="document_edge",
    )
    backend.platform_context = replace(backend.platform_context, surrounding_text=captured)
    _, first_events = _run(session, "captured-first", "hello")
    backend.platform_context = replace(backend.platform_context, surrounding_text=None)
    source.increment("keyboard")
    _, missing_events = _run(session, "missing-second", "world")
    _, inferred_events = _run(session, "inferred-third", "again")
    backend.platform_context = replace(backend.platform_context, surrounding_text=captured)
    _, recovered_events = _run(session, "captured-fourth", "done")

    contexts = [
        _one(events, EffectiveInsertionContextResolved)
        for events in (first_events, missing_events, inferred_events, recovered_events)
    ]
    assert [context.left_context_source for context in contexts] == [
        "captured", "unavailable", "dictation_continuity", "captured"
    ]
    assert [context.resolution_reason for context in contexts] == [
        "captured_context_available", "external_keyboard_changed", "chain_valid",
        "captured_context_available",
    ]
    assert contexts[0].left_text == contexts[3].left_text == "actual application text"
    assert contexts[2].left_text == "world"
    assert contexts[2].continuity_source_utterance_id == "missing-second"
    captures = [context.capture_diagnostics for context in contexts]
    assert all(capture is not None and capture.source == "fresh" for capture in captures)
    assert [capture.content_status for capture in captures if capture is not None] == [
        "available", "unavailable", "unavailable", "available"
    ]


def test_before_preparation_invalidation_preserves_the_input_cause() -> None:
    session, _, source = _session()
    _run(session, "first", "hello")
    original_recheck = session._recheck_dictation_context_lease

    def invalidate_then_recheck(
        application: PreparedMixedTextApplication,
        *,
        reason: str,
    ) -> PreparedMixedTextApplication:
        if reason == "lease_changed_before_state_prepare":
            source.increment("keyboard")
        return original_recheck(application, reason=reason)

    session._recheck_dictation_context_lease = invalidate_then_recheck  # type: ignore[method-assign]
    _, events = _run(session, "second", "world")
    effective = _one(events, EffectiveInsertionContextResolved)

    assert effective.left_context_source == "unavailable"
    assert effective.resolution_reason == "lease_changed_before_state_prepare"
    assert effective.continuity_unavailable_reason == "external_keyboard_changed"
    assert effective.continuity_source_utterance_id == "first"


def test_input_during_delivery_does_not_relabel_the_inference_already_used() -> None:
    session, backend, source = _session()
    _run(session, "first", "hello")
    execute_text = backend.execute_text

    def execute_then_invalidate(*args, **kwargs):  # type: ignore[no-untyped-def]
        result = execute_text(*args, **kwargs)
        source.increment("keyboard")
        return result

    backend.execute_text = execute_then_invalidate  # type: ignore[method-assign]
    _, events = _run(session, "second", "world")
    effective = _one(events, EffectiveInsertionContextResolved)
    continuity = _one(events, DictationContinuity)

    assert effective.left_context_source == "dictation_continuity"
    assert effective.resolution_reason == continuity.resolution_reason == "chain_valid"
    assert continuity.reason == "continuity_changed_during_delivery"
    assert continuity.update == "cleared"
    backend.execute_text = execute_text  # type: ignore[method-assign]
    _, restarted_events = _run(session, "third", "again")
    restarted = _one(restarted_events, EffectiveInsertionContextResolved)
    assert restarted.resolution_reason == "no_chain"
    assert restarted.continuity_unavailable_reason == "continuity_changed_during_delivery"


def test_failed_delivery_keeps_resolution_then_explains_missing_chain_until_reseeded() -> None:
    session, backend, source = _session()
    _run(session, "first", "hello")
    source.increment("keyboard")
    backend.delivery = "partial"
    _, failed_events = _run(session, "failed", "world")
    failed = _one(failed_events, DictationContinuity)
    effective = _one(failed_events, EffectiveInsertionContextResolved)

    assert failed.reason.startswith("attempt_failed:")
    assert failed.resolution_reason == effective.resolution_reason == "external_keyboard_changed"

    backend.delivery = "complete"
    _, restarted_events = _run(session, "restarted", "fresh")
    restarted = _one(restarted_events, EffectiveInsertionContextResolved)
    assert restarted.resolution_reason == "no_chain"
    assert restarted.continuity_unavailable_reason == failed.reason
    _, continued_events = _run(session, "continued", "again")
    continued = _one(continued_events, EffectiveInsertionContextResolved)
    assert continued.resolution_reason == "chain_valid"
    assert continued.continuity_unavailable_reason is None
    assert continued.continuity_source_utterance_id == "restarted"


def test_non_text_effect_records_clear_cause_but_directive_does_not_replace_it() -> None:
    session, _, _ = _session()
    _, initial_events = _run(session, "first", "hello")
    initial = _one(initial_events, EffectiveInsertionContextResolved)
    assert initial.resolution_reason == "no_chain"
    assert initial.continuity_unavailable_reason is None
    _run(session, "command", "up")
    _run(session, "directive", "caps on")
    _, restarted_events = _run(session, "restarted", "fresh")
    restarted = _one(restarted_events, EffectiveInsertionContextResolved)

    assert restarted.resolution_reason == "no_chain"
    assert restarted.continuity_unavailable_reason == "preceding_voice_muffin_effect"


def test_captured_context_seeds_even_when_selection_state_is_unknown() -> None:
    session, backend, _ = _session()
    selection = backend.platform_context.selection
    backend.platform_context = replace(
        backend.platform_context,
        selection=None,
        surrounding_text=SurroundingTextContext(
            before="app text", before_edge="contiguous", after_edge="document_edge"
        ),
    )
    _, captured_events = _run(session, "captured", "hello")
    captured = _one(captured_events, DictationContinuity)
    assert (captured.mode, captured.update) == ("captured", "seeded")
    assert captured.selection_unavailable
    assert session.dictation_context_chain is not None
    backend.platform_context = replace(
        backend.platform_context,
        selection=selection,
        surrounding_text=None,
    )
    _, missing_events = _run(session, "missing", "world")
    missing = _one(missing_events, EffectiveInsertionContextResolved)

    # M124: the standby seeded under an unknown selection bridges the capture gap.
    assert missing.resolution_reason == "chain_valid"
    assert missing.continuity_unavailable_reason is None
    assert missing.continuity_source_utterance_id == "captured"


def test_no_text_pattern_control_gets_smart_spacing_from_the_chain() -> None:
    """M124 worked example: no selection state and no surrounding text at all."""

    session, backend, source = _session()
    backend.platform_context = replace(
        backend.platform_context,
        selection=None,
        surrounding_text=None,
    )

    _, first_events = _run(session, "first", "hello")
    _, second_events = _run(session, "second", "world")
    source.increment("keyboard")
    _, third_events = _run(session, "third", "again")

    first = _one(first_events, DictationContinuity)
    second = _one(second_events, DictationContinuity)
    third = _one(third_events, DictationContinuity)
    assert (first.mode, first.update, first.reason) == ("exact_seed", "seeded", "no_chain")
    assert (second.mode, second.update, second.reason) == (
        "inferred_left",
        "extended",
        "chain_valid",
    )
    assert (third.mode, third.update, third.reason) == (
        "exact_seed",
        "seeded",
        "external_keyboard_changed",
    )
    assert all(event.selection_unavailable for event in (first, second, third))
    assert (second.tail_before, second.tail_after) == ("hello", "hello world")
    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        "hello",
        " world",
        "again",
    ]
    assert "selection=unavailable" in _format_event(second)


def _session(
    *,
    source: ContinuityInvalidationSource | None = None,
    store: StateStore | None = None,
    app_config: AppConfig | None = None,
) -> tuple[
    CommandSession,
    DeterministicLiveBackend,
    ContinuityInvalidationSource,
]:
    selected_source = source or ContinuityInvalidationSource()
    backend = DeterministicLiveBackend()
    backend.invalidation_source = selected_source
    backend.platform_context = replace(
        backend.platform_context,
        surrounding_text=None,
    )
    selected_config = app_config or config()
    session = CommandSession(
        selected_config,
        navigation_specs(),
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(
            selected_config,
            backend.info(),
        ),
        state_store=store,
        invalidation_source=selected_source,
    )
    session._publish_invalidation_source(
        selected_source
    )
    return session, backend, selected_source


def _selection_session() -> tuple[
    CommandSession,
    ContinuitySelectionBackend,
    ContinuityInvalidationSource,
]:
    selected_source = ContinuityInvalidationSource()
    backend = ContinuitySelectionBackend()
    backend.invalidation_source = selected_source
    backend.platform_context = replace(
        backend.platform_context,
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding_text=None,
    )
    selected_config = config()
    select = CommandSpec(
        id="edit.select_text",
        spoken_patterns=("select <phrase>",),
        slots={"phrase": SlotSpec("phrase", "document_text")},
        steps=(SelectTextRangeStep("phrase"),),
        risk="medium",
        auto_release=False,
    )
    session = CommandSession(
        selected_config,
        (*navigation_specs(), select),
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(
            selected_config,
            backend.info(),
        ),
        invalidation_source=selected_source,
    )
    session._publish_invalidation_source(selected_source)
    return session, backend, selected_source


def _sheets_session(
    *,
    source: ContinuityInvalidationSource | None = None,
    store: StateStore | None = None,
    app_config: AppConfig | None = None,
) -> tuple[
    CommandSession,
    DeterministicLiveBackend,
    ContinuityInvalidationSource,
]:
    session, backend, selected_source = _session(
        source=source,
        store=store,
        app_config=app_config,
    )
    _apply_sheets_gridcell(backend)
    return session, backend, selected_source


def _apply_sheets_gridcell(backend: DryRunBackend) -> None:
    platform = backend.platform_context
    active = platform.windows.active_window
    assert active is not None
    assert platform.focus is not None
    backend.platform_context = replace(
        platform,
        platform=PlatformContext(backend="windows"),
        windows=WindowCatalog(
            active_window=active,
            windows=(
                WindowInfo(
                    active,
                    title="Budget - Google Sheets - Google Chrome",
                    app_name="chrome",
                    is_active=True,
                    is_visible=True,
                ),
            ),
        ),
        focus=replace(
            platform.focus,
            role="data_item (50029)",
            is_editable=False,
            owner_window=active,
        ),
        surrounding_text=SurroundingTextContext(
            before_edge="contiguous",
            after_edge="contiguous",
        ),
        foreground_consistent=True,
    )


def _one(
    events: list[RuntimeEvent],
    event_type: type[_EventT],
) -> _EventT:
    values = [
        event for event in events if isinstance(event, event_type)
    ]
    assert len(values) == 1
    return values[0]
