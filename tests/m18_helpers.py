# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from tests.m136_helpers import SHIPPED_APPLICATIONS
from voice_muffin.audio.spans import SampleSpan
from voice_muffin.commands.model import (
    DeclaredPayload,
    ProgramExecutionIdentity,
    TokenSpan,
)
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.context.model import (
    AdjacentEdgeStatus,
    CapabilityReport,
    ContextCaptureReceipt,
    ContextQuality,
    ContextSnapshot,
    DocumentContext,
    ElementRef,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    SyntaxContext,
    VoiceMuffinContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.directives.interpreter import (
    DirectiveStateInterpreter,
    DirectiveTransitionProposal,
)
from voice_muffin.directives.model import DirectiveStep
from voice_muffin.insertion.context_view import (
    EffectiveInsertionContext,
    EndpointFinalContext,
    build_final_context,
    derive_effective_insertion_context,
)
from voice_muffin.insertion.model import EffectiveInsertionPolicy
from voice_muffin.insertion.policy import (
    InsertionPolicyResolver,
    insertion_policy_from_data,
    load_default_insertion_policy,
)
from voice_muffin.lexicon.model import LexiconSnapshot
from voice_muffin.lexicon.proposal import LexiconProposal
from voice_muffin.platform.base import CaptureGroup
from voice_muffin.recognition.model import (
    RecognitionPositionalCaseCandidate,
    RecognitionTextTrace,
)
from voice_muffin.recognition.payload import PayloadRecognition
from voice_muffin.recognition.quality import QualityRecognitionOutcome
from voice_muffin.transcription.compiler import TextPlanCompiler
from voice_muffin.transcription.guidelines import (
    TranscriptionGuidelineResolver,
    load_default_transcription_guidelines,
)
from voice_muffin.transcription.model import (
    EffectiveTranscriptionGuidelines,
    TextPlan,
    TextRenderRequest,
    TextRenderResult,
)
from voice_muffin.transcription.renderer import TextRenderer
from voice_muffin.transcription.replacements import ReplacementCatalog

GENERATION = "m18-generation"


@dataclass(frozen=True)
class M18Case:
    identity: ProgramExecutionIdentity
    final_context: EndpointFinalContext
    transition: DirectiveTransitionProposal
    payload: PayloadRecognition
    policy: EffectiveInsertionPolicy
    guidelines: EffectiveTranscriptionGuidelines
    insertion_context: EffectiveInsertionContext
    plan: TextPlan
    result: TextRenderResult
    request: TextRenderRequest | None = None
    renderer: TextRenderer | None = None


def render_case(
    payload_text: str = "hello",
    *,
    app: str = "notepad",
    document_language: str = "plaintext",
    left_text: str = "",
    right_text: str = "",
    left_edge: AdjacentEdgeStatus = "document_edge",
    right_edge: AdjacentEdgeStatus = "document_edge",
    replacing_selection: bool = False,
    selected_text: str = "",
    before_truncated: bool = False,
    after_truncated: bool = False,
    quality: ContextQuality = ContextQuality(),
    before_state: DirectiveState | None = None,
    directive_ids: tuple[str, ...] = (),
    positional_case_candidate: RecognitionPositionalCaseCandidate | None = None,
    max_render_chars: int = 16_384,
    insertion_policy_default: Literal["smart", "exact"] | None = None,
    replacement_catalog: ReplacementCatalog | None = None,
    lexicon: LexiconSnapshot | None = None,
    # A proposal is made for one compiled plan, so a factory receives it.
    lexicon_proposal: (
        LexiconProposal | Callable[[TextPlan], LexiconProposal] | None
    ) = None,
) -> M18Case:
    selected_before_state = before_state or DirectiveState()
    identity = ProgramExecutionIdentity(
        utterance_id="m18",
        program_id="m18:program",
        candidate_id="m18:candidate",
        program_source="general",
        endpoint_context_id="m18:endpoint",
        endpoint_generation=18,
    )
    directives = tuple(
        _directive_step(index, directive_id)
        for index, directive_id in enumerate(directive_ids)
    )
    owner = "directive_prefix" if directives else "plain"
    interpreter = DirectiveStateInterpreter(
        load_default_directive_catalog()
    )
    timeline = interpreter.build_timeline(
        payload_text=payload_text,
        leading=directives,
        before=selected_before_state,
    )
    transition = interpreter.prepare(
        before=selected_before_state,
        directives=directives,
        form="directive_payload" if directives else "plain_payload",
        has_payload=True,
        identity=identity,
        configuration_generation=GENERATION,
        timeline=timeline,
    )
    word_count = payload_text.count(" ") + 1
    payload_start = len(directives) * 2
    quality_outcome = (
        None
        if positional_case_candidate is None
        else QualityRecognitionOutcome(
            utterance_id=identity.utterance_id,
            quality_session_id="m18:quality",
            provider_id="whisper",
            model_id="base.en",
            purpose=(
                "whole_utterance" if owner == "plain" else "explicit_payload"
            ),
            status="success",
            canonical_audio_span=SampleSpan(0, 160),
            text=payload_text,
            use=(
                "fast_plain_payload"
                if owner == "plain"
                else "timely_quality_payload"
            ),
            started_monotonic=1.0,
            completed_monotonic=1.1,
            decode_duration_ms=1.0,
            decode_duration_known=True,
            provider_text_trace=RecognitionTextTrace(
                raw_text=payload_text,
                canonical_text=payload_text,
                published_text=payload_text,
                positional_case_candidate=positional_case_candidate,
            ),
        )
    )
    payload = PayloadRecognition(
        text=payload_text,
        source=(
            "quality"
            if positional_case_candidate is not None
            else "general_fallback"
        ),
        quality_outcome=quality_outcome,
        declared_payload=DeclaredPayload(
            owner=owner,
            slot_name=None,
            token_span=TokenSpan(
                payload_start,
                payload_start + word_count,
            ),
            fallback_text=payload_text,
        ),
        identity=identity,
        fallback_reason=(
            None
            if positional_case_candidate is not None
            else "provider_unavailable"
        ),
        fallback_disposition=(
            None if positional_case_candidate is not None else "provider_absent"
        ),
    )
    final = _final_context(
        identity,
        app=app,
        document_language=document_language,
        left_text=left_text,
        right_text=right_text,
        left_edge=left_edge,
        right_edge=right_edge,
        replacing_selection=replacing_selection,
        selected_text=selected_text,
        before_truncated=before_truncated,
        after_truncated=after_truncated,
        quality=quality,
        directive_state=selected_before_state,
    )
    # Behavior tests can select an isolated policy without depending on shipped app preferences.
    policy_configuration = (
        load_default_insertion_policy()
        if insertion_policy_default is None
        else insertion_policy_from_data(
            {
                "schema_version": 1,
                "default": insertion_policy_default,
                "rules": [],
            }
        )
    )
    policy = InsertionPolicyResolver(policy_configuration).resolve(
        final,
        configuration_generation=GENERATION,
        applications=SHIPPED_APPLICATIONS,
    )
    guidelines = TranscriptionGuidelineResolver(
        load_default_transcription_guidelines()
    ).resolve(
        final,
        transition,
        configuration_generation=GENERATION,
    )
    insertion_context = derive_effective_insertion_context(final)
    compiled = TextPlanCompiler(max_render_chars).compile(
        payload=payload,
        directive_transition=transition,
        guidelines=guidelines,
        configuration_generation=GENERATION,
    )
    assert isinstance(compiled, TextPlan)
    renderer = TextRenderer(
        max_render_chars,
        replacement_catalog=replacement_catalog,
    )
    request = TextRenderRequest(
        identity=identity,
        plan=compiled,
        directive_transition=transition,
        insertion_policy=policy,
        guidelines=guidelines,
        insertion_context=insertion_context,
        configuration_generation=GENERATION,
        lexicon=lexicon,
        lexicon_proposal=(
            lexicon_proposal(compiled)
            if callable(lexicon_proposal)
            else lexicon_proposal
        ),
    )
    result = renderer.render(request=request)
    return M18Case(
        identity,
        final,
        transition,
        payload,
        policy,
        guidelines,
        insertion_context,
        compiled,
        result,
        request,
        renderer,
    )


def _final_context(
    identity: ProgramExecutionIdentity,
    *,
    app: str,
    document_language: str,
    left_text: str,
    right_text: str,
    left_edge: AdjacentEdgeStatus,
    right_edge: AdjacentEdgeStatus,
    replacing_selection: bool,
    selected_text: str,
    before_truncated: bool,
    after_truncated: bool,
    quality: ContextQuality,
    directive_state: DirectiveState,
) -> EndpointFinalContext:
    window = WindowRef("m18", "window")
    groups = frozenset(CaptureGroup)
    snapshot = ContextSnapshot(
        snapshot_id=identity.endpoint_context_id,
        utterance_id=identity.utterance_id,
        environment_generation=identity.endpoint_generation,
        windows=WindowCatalog(
            active_window=window,
            windows=(
                WindowInfo(
                    window,
                    app_name=app,
                    is_active=True,
                    is_visible=True,
                ),
            ),
        ),
        focus=FocusContext(
            element_ref=ElementRef("m18", "focus"),
            role="edit",
            is_editable=True,
            is_password=False,
            owner_window=window,
        ),
        selection=SelectionContext(
            text=selected_text,
            text_hash=hashlib.sha256(
                selected_text.encode("utf-8", errors="surrogatepass")
            ).hexdigest(),
            is_collapsed=not replacing_selection,
        ),
        document=DocumentContext(
            language_id=document_language,
        ),
        surrounding_text=SurroundingTextContext(
            before=left_text,
            selected=selected_text,
            after=right_text,
            before_truncated=before_truncated,
            after_truncated=after_truncated,
            before_edge=left_edge,
            after_edge=right_edge,
        ),
        syntax=SyntaxContext(programming_language=document_language),
        voice_muffin=VoiceMuffinContext(
            directive_state=directive_state
        ),
        capabilities=CapabilityReport(
            can_list_windows=True,
            can_get_focused_element=True,
            can_get_selection_text=True,
            can_get_full_document_text=True,
            can_get_surrounding_text=True,
            can_get_syntax_scope=True,
            can_replace_text_range=True,
        ),
        quality=quality,
    )
    receipt = ContextCaptureReceipt(
        snapshot_id=snapshot.snapshot_id,
        environment_generation=snapshot.environment_generation,
        requested_groups=groups,
        obtained_groups=groups,
        foreground_consistent=True,
        active_window=window,
    )
    final = build_final_context(
        identity,
        snapshot,
        receipt,
        had_preceding_effects=False,
    )
    assert isinstance(final, EndpointFinalContext)
    return final


def _directive_step(index: int, directive_id: str) -> DirectiveStep:
    if directive_id in {
        "initial_caps_on",
        "all_caps_on",
        "no_caps_on",
        "caps_off",
    }:
        axis = "capitalization"
        lifetime = "persistent"
    elif directive_id in {
        "initial_cap_next",
        "all_caps_next",
        "no_caps_next",
    }:
        axis = "capitalization"
        lifetime = "one_shot"
    elif directive_id == "no_space":
        axis = "spacing"
        lifetime = "one_shot"
    elif directive_id == "numeral_next":
        axis = "numbers"
        lifetime = "one_shot"
    elif directive_id == "literal_next":
        axis = "literals"
        lifetime = "one_shot"
    else:
        raise ValueError(f"unsupported M18 fixture directive: {directive_id}")
    return DirectiveStep(
        index=index,
        token_span=TokenSpan(index * 2, index * 2 + 2),
        directive_id=directive_id,
        axis=axis,
        lifetime=lifetime,
    )
