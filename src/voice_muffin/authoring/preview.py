# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Effect-free previews through the real matcher and the real renderer.

Nothing here learns, saves, types, or touches a live dictation record: every
input is an immutable value, and the rendering context is a synthetic empty
document rather than a captured one.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from voice_muffin.commands.model import (
    DeclaredPayload,
    ProgramExecutionIdentity,
    TokenSpan,
)
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.context.model import (
    CapabilityReport,
    ContextCaptureReceipt,
    ContextSnapshot,
    ElementRef,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    VoiceMuffinContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import AppConfig
from voice_muffin.directives.interpreter import DirectiveStateInterpreter
from voice_muffin.insertion.context_view import (
    UnavailableFinalContext,
    build_final_context,
    derive_effective_insertion_context,
)
from voice_muffin.insertion.model import NO_APPLICATION_TYPING
from voice_muffin.insertion.policy import InsertionPolicyResolver
from voice_muffin.lexicon.matcher import build_lexicon_index, match_segment, span_words
from voice_muffin.lexicon.model import (
    LexiconSnapshot,
    UserReplacementEntry,
    VocabularyEntry,
    lexicon_generation_for,
)
from voice_muffin.lexicon.pronunciations import (
    ensure_automatic_pronunciation,
    refresh_vocabulary_pronunciations,
)
from voice_muffin.lexicon.proposal import LexiconProposer
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.platform.base import CaptureGroup
from voice_muffin.recognition.payload import PayloadRecognition
from voice_muffin.runtime.lexicon_context import scoring_context_for
from voice_muffin.transcription.compiler import TextPlanCompiler
from voice_muffin.transcription.guidelines import TranscriptionGuidelineResolver
from voice_muffin.transcription.model import (
    TextCompileFailure,
    TextInsertionProposal,
    TextRenderFailure,
    TextRenderRequest,
)
from voice_muffin.transcription.punctuation import SpokenPunctuationCatalog
from voice_muffin.transcription.renderer import TextRenderer


@dataclass(frozen=True)
class MatchPreviewRow:
    """One candidate the matcher considered, competitors included."""

    start: int
    end: int
    heard: str
    entry_id: str
    written: str
    matched: str
    heard_phones: tuple[str, ...]
    entry_phones: tuple[str, ...]
    similarity: float
    score: float
    disposition: str
    no_op: bool
    # True for the entry being edited, so competitors stay recognizable.
    is_draft: bool


@dataclass(frozen=True)
class MatchPreview:
    text: str
    rows: tuple[MatchPreviewRow, ...]
    # Why the phonetic pass could not run; exact spellings still match.
    phones_unavailable: str = ""
    phones_identity: str = ""
    apply_threshold: float = 0.0
    offer_threshold: float = 0.0
    auto_replace: bool = True


def snapshot_with_vocabulary(
    snapshot: LexiconSnapshot, draft: VocabularyEntry
) -> LexiconSnapshot:
    """The live snapshot with one validated draft substituted in memory."""

    vocabulary = tuple(
        sorted(
            (*(value for value in snapshot.vocabulary if value.id != draft.id), draft),
            key=lambda value: value.id,
        )
    )
    return _with(snapshot, vocabulary=vocabulary, replacements=snapshot.replacements)


def snapshot_with_replacement(
    snapshot: LexiconSnapshot, draft: UserReplacementEntry
) -> LexiconSnapshot:
    replacements = tuple(
        sorted(
            (*(value for value in snapshot.replacements if value.id != draft.id), draft),
            key=lambda value: value.id,
        )
    )
    return _with(snapshot, vocabulary=snapshot.vocabulary, replacements=replacements)


def snapshot_with_builtin(snapshot: LexiconSnapshot, draft: UserReplacementEntry) -> LexiconSnapshot:
    """The live snapshot with one built-in literal overridden in memory."""

    return _with(
        replace(snapshot, builtin_changes=snapshot.builtin_changes.with_override(draft)),
        vocabulary=snapshot.vocabulary,
        replacements=snapshot.replacements,
    )


def _with(
    snapshot: LexiconSnapshot,
    *,
    vocabulary: tuple[VocabularyEntry, ...],
    replacements: tuple[UserReplacementEntry, ...],
) -> LexiconSnapshot:
    return LexiconSnapshot(
        locale=snapshot.locale,
        generation=lexicon_generation_for(
            locale=snapshot.locale,
            vocabulary=vocabulary,
            replacements=replacements,
            corrections_digest=snapshot.generation.corrections_digest,
            builtin_changes=snapshot.builtin_changes,
        ),
        vocabulary=vocabulary,
        replacements=replacements,
        load_errors=snapshot.load_errors,
        learned=snapshot.learned,
        validity_revision=snapshot.validity_revision,
        builtin_changes=snapshot.builtin_changes,
    )


def preview_match(
    text: str,
    snapshot: LexiconSnapshot,
    config: AppConfig,
    service: PronunciationService | None,
    *,
    draft: VocabularyEntry | None = None,
) -> MatchPreview:
    """Run the M127 matcher over typed text, with an unsaved draft in place."""

    failure = ""
    if draft is not None:
        draft = ensure_automatic_pronunciation(draft)
        if service is not None:
            refresh = refresh_vocabulary_pronunciations((draft,), service)
            draft = refresh.entries[0]
            failure = refresh.failure or ""
        snapshot = snapshot_with_vocabulary(snapshot, draft)
    phones: dict[str, tuple[str, ...]] = {}
    identity = ""
    if service is None:
        failure = "no pronunciation service is available"
    elif not failure:
        spoken = tuple(dict.fromkeys(word.text.casefold() for word in span_words(text)))
        try:
            phones = dict(zip(spoken, service.pronounce(spoken), strict=True))
            identity = service.provider.identity
        except RuntimeError as exc:
            failure = str(exc)
    result = match_segment(
        text,
        build_lexicon_index(snapshot),
        phones,
        context=LexiconScoringContext(),
        config=config.lexicon,
        common_words=config.common_words,
        phones_identity=identity,
        stopwords=config.stopwords.words,
    )
    return MatchPreview(
        text=text,
        rows=tuple(
            MatchPreviewRow(
                start=value.start,
                end=value.end,
                heard=value.heard,
                entry_id=value.entry_id,
                written=value.written,
                matched=f"{value.matched_source}: {value.matched_spelling or '(phones)'}",
                heard_phones=value.heard_phones,
                entry_phones=value.matched_phones,
                similarity=value.p,
                score=value.score,
                disposition=value.disposition,
                no_op=value.no_op,
                is_draft=draft is not None and value.entry_id == draft.id,
            )
            for value in result.candidates
        ),
        phones_unavailable=failure,
        phones_identity=identity,
        apply_threshold=config.lexicon.scoring.apply_threshold,
        offer_threshold=config.lexicon.scoring.offer_threshold,
        auto_replace=config.lexicon.auto_replace,
    )


@dataclass(frozen=True)
class RenderPreview:
    """What dictating the text would type at the start of an empty document."""

    text: str
    rendered: str | None
    failure: str = ""
    # "layer:id form -> written" for each hard replacement that decided text.
    replacements: tuple[str, ...] = ()


def preview_render(
    text: str,
    config: AppConfig,
    *,
    snapshot: LexiconSnapshot | None = None,
    punctuation: SpokenPunctuationCatalog | None = None,
    service: PronunciationService | None = None,
    before: str = "",
) -> RenderPreview:
    """Compile and render typed text exactly as dictation would, without any effect."""

    text = " ".join(text.split())
    if not text:
        return RenderPreview(text, None, "type some text to preview")
    catalog = config.spoken_punctuation_catalog if punctuation is None else punctuation
    identity = ProgramExecutionIdentity(
        utterance_id="authoring-preview",
        program_id="authoring-preview:program",
        candidate_id="authoring-preview:candidate",
        program_source="general",
        endpoint_context_id="authoring-preview:endpoint",
        endpoint_generation=1,
    )
    generation = config.configuration_generation
    # A fresh, empty directive state: a preview consumes none of the live one.
    state = DirectiveState()
    interpreter = DirectiveStateInterpreter(config.directive_catalog)
    timeline = interpreter.build_timeline(payload_text=text, leading=(), before=state)
    transition = interpreter.prepare(
        before=state,
        directives=(),
        form="plain_payload",
        has_payload=True,
        identity=identity,
        configuration_generation=generation,
        timeline=timeline,
    )
    final = build_final_context(
        identity, *_empty_document(identity, before, config), had_preceding_effects=False
    )
    if isinstance(final, UnavailableFinalContext):
        return RenderPreview(text, None, f"preview context unavailable: {final.reason}")
    policy = InsertionPolicyResolver(config.insertion_policy).resolve(
        final,
        configuration_generation=generation,
        # A preview types into no application: only the rules and the default.
        applications=NO_APPLICATION_TYPING,
    )
    guidelines = TranscriptionGuidelineResolver(config.transcription_guidelines).resolve(
        final, transition, configuration_generation=generation
    )
    insertion = derive_effective_insertion_context(final)
    bound = config.transcription.max_render_chars
    plan = TextPlanCompiler(bound, spoken_punctuation_catalog=catalog).compile(
        payload=PayloadRecognition(
            text=text,
            source="general_fallback",
            quality_outcome=None,
            declared_payload=DeclaredPayload(
                owner="plain",
                slot_name=None,
                token_span=TokenSpan(0, len(text.split())),
                fallback_text=text,
            ),
            identity=identity,
            fallback_reason="provider_unavailable",
            fallback_disposition="provider_absent",
        ),
        directive_transition=transition,
        guidelines=guidelines,
        configuration_generation=generation,
    )
    if isinstance(plan, TextCompileFailure):
        return RenderPreview(text, None, f"compile: {plan.code} {plan.details_code or ''}".strip())
    request = TextRenderRequest(
        identity=identity,
        plan=plan,
        directive_transition=transition,
        insertion_policy=policy,
        guidelines=guidelines,
        insertion_context=insertion,
        configuration_generation=generation,
        lexicon=snapshot,
    )
    if snapshot is not None and service is not None:
        (proposal,) = LexiconProposer(
            config.lexicon,
            common_words=config.common_words,
            stopwords=config.stopwords.words,
        ).propose(
            plan,
            snapshot,
            (scoring_context_for(insertion),),
            service=service,
            proposal_id="lexicon:authoring-preview",
        )
        request = replace(request, lexicon_proposal=proposal)
    rendered = TextRenderer(
        bound,
        spoken_punctuation_catalog=catalog,
        number_catalog=config.number_catalog,
        replacement_catalog=config.replacement_catalog,
    ).render(request)
    if isinstance(rendered, TextRenderFailure):
        return RenderPreview(
            text, None, f"render: {rendered.code} {rendered.details_code or ''}".strip()
        )
    assert isinstance(rendered, TextInsertionProposal)
    return RenderPreview(
        text,
        rendered.rendered_text,
        replacements=tuple(
            f"{value.layer}:{value.entry_id} {value.form!r} "
            f"{value.outcome} -> {value.rendered_text!r}"
            for value in rendered.replacement_decisions
        ),
    )


def _empty_document(
    identity: ProgramExecutionIdentity, before: str, config: AppConfig
) -> tuple[ContextSnapshot, ContextCaptureReceipt]:
    """A complete, editable, synthetic document: nothing is captured from the screen."""

    window = WindowRef("authoring-preview", "window")
    snapshot = ContextSnapshot(
        snapshot_id=identity.endpoint_context_id,
        utterance_id=identity.utterance_id,
        environment_generation=identity.endpoint_generation,
        windows=WindowCatalog(
            active_window=window,
            windows=(WindowInfo(window, app_name="preview", is_active=True, is_visible=True),),
        ),
        focus=FocusContext(
            element_ref=ElementRef("authoring-preview", "focus"),
            role="edit",
            is_editable=True,
            is_password=False,
            owner_window=window,
        ),
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding_text=SurroundingTextContext(
            before=before,
            selected="",
            after="",
            before_truncated=False,
            after_truncated=False,
            before_edge="contiguous" if before else "document_edge",
            after_edge="document_edge",
        ),
        voice_muffin=VoiceMuffinContext(locale=config.directives.locale),
        capabilities=CapabilityReport(
            can_list_windows=True,
            can_get_focused_element=True,
            can_get_selection_text=True,
            can_get_full_document_text=True,
            can_get_surrounding_text=True,
            can_replace_text_range=True,
        ),
    )
    groups = frozenset(CaptureGroup)
    return snapshot, ContextCaptureReceipt(
        snapshot_id=snapshot.snapshot_id,
        environment_generation=snapshot.environment_generation,
        requested_groups=groups,
        obtained_groups=groups,
        foreground_consistent=True,
        active_window=window,
    )


__all__ = [
    "MatchPreview",
    "MatchPreviewRow",
    "RenderPreview",
    "preview_match",
    "preview_render",
    "snapshot_with_builtin",
    "snapshot_with_replacement",
    "snapshot_with_vocabulary",
]
