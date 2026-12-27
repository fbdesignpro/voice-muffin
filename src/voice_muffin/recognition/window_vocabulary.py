# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import Protocol

from voice_muffin.context.model import WindowCatalog, WindowInfo, WindowRef
from voice_muffin.recognition.model import BiasVocabularyMode
from voice_muffin.recognition.spoken_forms import (
    DEFAULT_CONTEXT_SPOKEN_FORM_PROVIDER,
    SPOKEN_FORM_PROVENANCE_ORDER,
    ContextSpokenFormProvider,
    SpokenForm,
    SpokenFormProvenance,
    tokenize_context_text,
)

DEFAULT_BIAS_CONTEXT_MAX_DYNAMIC_WORDS = 512


class ModelLexicon(Protocol):
    """Recognizer-owned, worker-thread-only model membership seam."""

    def contains(self, word: str) -> bool: ...


@dataclass(frozen=True)
class WindowRecognitionTerms:
    """Expanded app/title terms consumed by the order-insensitive M12 scorer."""

    app_tokens: tuple[str, ...]
    title_tokens: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("app_tokens", "title_tokens"):
            values = getattr(self, name)
            if len(values) != len(set(values)):
                raise ValueError(f"{name} must be unique")
            if any(tokenize_context_text(value) != (value,) for value in values):
                raise ValueError(f"{name} must contain normalized context tokens")


@dataclass(frozen=True)
class WindowVocabularyInput:
    """Ref-free passive input derived from an already captured window catalog."""

    source_candidate_words: tuple[str, ...]
    source_window_count: int
    captured_at_ns: int
    provider_locale: str = "en-US"
    literal_candidate_count: int = 0
    generated_candidate_count: int = 0
    provenance_counts: tuple[tuple[SpokenFormProvenance, int], ...] = ()

    def __post_init__(self) -> None:
        if len(self.source_candidate_words) != len(set(self.source_candidate_words)):
            raise ValueError("source_candidate_words must be unique")
        if any(
            not word or word != word.casefold() for word in self.source_candidate_words
        ):
            raise ValueError("source_candidate_words must be non-empty casefolded words")
        if self.source_window_count < 0:
            raise ValueError("source_window_count must be non-negative")
        if self.captured_at_ns < 0:
            raise ValueError("captured_at_ns must be non-negative")
        _validate_spoken_form_metadata(
            self.provider_locale,
            self.literal_candidate_count,
            self.generated_candidate_count,
            self.provenance_counts,
            source_word_count=len(self.source_candidate_words),
        )


@dataclass(frozen=True)
class PreparedBiasVocabulary:
    """Immutable grammar metadata safe to retain on a recognition ticket."""

    source_candidate_words: tuple[str, ...]
    dynamic_words: tuple[str, ...]
    grammar_words: tuple[str, ...]
    version: int
    prepared_at_ns: int
    source_window_count: int
    omitted_oov_count: int
    truncated_count: int
    provider_locale: str = "en-US"
    literal_candidate_count: int = 0
    generated_candidate_count: int = 0
    provenance_counts: tuple[tuple[SpokenFormProvenance, int], ...] = ()

    def __post_init__(self) -> None:
        if len(self.source_candidate_words) != len(set(self.source_candidate_words)):
            raise ValueError("source_candidate_words must be unique")
        if self.dynamic_words != tuple(sorted(set(self.dynamic_words))):
            raise ValueError("dynamic_words must be sorted and unique")
        if len(self.grammar_words) != len(set(self.grammar_words)):
            raise ValueError("grammar_words must be unique")
        for name in (
            "version",
            "prepared_at_ns",
            "source_window_count",
            "omitted_oov_count",
            "truncated_count",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        _validate_spoken_form_metadata(
            self.provider_locale,
            self.literal_candidate_count,
            self.generated_candidate_count,
            self.provenance_counts,
            source_word_count=len(self.source_candidate_words),
        )

    @property
    def dynamic_cap_reached(self) -> bool:
        return self.truncated_count > 0


@dataclass(frozen=True)
class _ExpandedTextTerms:
    match_tokens: tuple[str, ...]
    words_with_provenance: tuple[tuple[str, SpokenFormProvenance], ...]


def window_recognition_terms(
    window: WindowInfo,
    *,
    provider: ContextSpokenFormProvider = DEFAULT_CONTEXT_SPOKEN_FORM_PROVIDER,
) -> WindowRecognitionTerms:
    """Build the shared unbudgeted app/title representation for one fresh window."""

    app = _expand_text(window.app_name, provider)
    title = _expand_text(window.title, provider)
    return WindowRecognitionTerms(app.match_tokens, title.match_tokens)


def build_window_recognition_terms(
    window: WindowInfo,
    *,
    provider: ContextSpokenFormProvider = DEFAULT_CONTEXT_SPOKEN_FORM_PROVIDER,
) -> WindowRecognitionTerms:
    """Compatibility spelling for callers that prefer an explicit builder name."""

    return window_recognition_terms(window, provider=provider)


def window_vocabulary_input(
    catalog: WindowCatalog,
    *,
    captured_at_ns: int,
    provider: ContextSpokenFormProvider = DEFAULT_CONTEXT_SPOKEN_FORM_PROVIDER,
    max_dynamic_words: int = DEFAULT_BIAS_CONTEXT_MAX_DYNAMIC_WORDS,
) -> WindowVocabularyInput:
    """Build M13C's generated, ref-free app/title source vocabulary."""

    _validate_max_dynamic_words(max_dynamic_words)
    locale = _provider_locale(provider)
    ordered_words: list[str] = []
    seen_words: set[str] = set()
    word_provenances: dict[str, set[SpokenFormProvenance]] = {}

    windows = sorted(
        catalog.windows,
        key=lambda window: _window_admission_key(window, catalog.active_window),
    )
    for window in windows:
        # App-name provenance must stay ahead of title provenance at the budget edge.
        for value in (window.app_name, window.title):
            expanded = _expand_text(value, provider)
            for word, provenance in expanded.words_with_provenance:
                word_provenances.setdefault(word, set()).add(provenance)
                if word in seen_words:
                    continue
                seen_words.add(word)
                ordered_words.append(word)

    # Below the cap no admission decision is possible, so canonicalize away capture
    # and z-order. Above it, retain the priority order the worker needs for budgeting.
    source_words = (
        tuple(sorted(ordered_words))
        if len(ordered_words) <= max_dynamic_words
        else tuple(ordered_words)
    )
    selected_provenance = {
        word: min(
            word_provenances[word],
            key=SPOKEN_FORM_PROVENANCE_ORDER.index,
        )
        for word in source_words
    }
    provenance_counter = Counter(selected_provenance.values())
    provenance_counts = tuple(
        (provenance, provenance_counter[provenance])
        for provenance in SPOKEN_FORM_PROVENANCE_ORDER
        if provenance_counter[provenance]
    )
    literal_count = provenance_counter["literal"]
    return WindowVocabularyInput(
        source_candidate_words=source_words,
        source_window_count=len(catalog.windows),
        captured_at_ns=captured_at_ns,
        provider_locale=locale,
        literal_candidate_count=literal_count,
        generated_candidate_count=len(source_words) - literal_count,
        provenance_counts=provenance_counts,
    )


def prioritize_application_words(
    source: WindowVocabularyInput, words: tuple[str, ...],
) -> WindowVocabularyInput:
    """Keep saved switch words ahead of transient titles under the existing word budget."""
    if not words:
        return source
    extra = len(set(words) - set(source.source_candidate_words))
    provenance = dict(source.provenance_counts)
    if provenance and extra:
        provenance["literal"] = provenance.get("literal", 0) + extra
    return replace(source,
                   source_candidate_words=tuple(dict.fromkeys((*words, *source.source_candidate_words))),
                   literal_candidate_count=source.literal_candidate_count + extra,
                   provenance_counts=tuple((kind, provenance[kind]) for kind in
                                           SPOKEN_FORM_PROVENANCE_ORDER if kind in provenance))


def initial_prepared_bias_vocabulary(
    fixed_command_words: tuple[str, ...],
    *,
    prepared_at_ns: int | None = None,
) -> PreparedBiasVocabulary:
    grammar_words = _grammar_union(fixed_command_words, ())
    return PreparedBiasVocabulary(
        source_candidate_words=(),
        dynamic_words=(),
        grammar_words=grammar_words,
        version=0,
        prepared_at_ns=time.monotonic_ns() if prepared_at_ns is None else prepared_at_ns,
        source_window_count=0,
        omitted_oov_count=0,
        truncated_count=0,
    )


def prepare_bias_vocabulary(
    source: WindowVocabularyInput,
    previous: PreparedBiasVocabulary,
    fixed_command_words: tuple[str, ...],
    lexicon: ModelLexicon,
    *,
    mode: BiasVocabularyMode,
    max_dynamic_words: int = DEFAULT_BIAS_CONTEXT_MAX_DYNAMIC_WORDS,
    prepared_at_ns: int | None = None,
) -> PreparedBiasVocabulary:
    """Filter and budget a passive input through the worker-owned model lexicon."""

    if mode != "command_plus_context":
        raise ValueError("dynamic window preparation requires command_plus_context")
    _validate_max_dynamic_words(max_dynamic_words)
    if prepared_source_matches(source, previous):
        return previous

    supported = tuple(
        word for word in source.source_candidate_words if lexicon.contains(word)
    )
    admitted = tuple(sorted(supported[:max_dynamic_words]))
    version = previous.version + (admitted != previous.dynamic_words)
    return PreparedBiasVocabulary(
        source_candidate_words=source.source_candidate_words,
        dynamic_words=admitted,
        grammar_words=_grammar_union(fixed_command_words, admitted),
        version=version,
        prepared_at_ns=time.monotonic_ns() if prepared_at_ns is None else prepared_at_ns,
        source_window_count=source.source_window_count,
        omitted_oov_count=len(source.source_candidate_words) - len(supported),
        truncated_count=max(0, len(supported) - max_dynamic_words),
        provider_locale=source.provider_locale,
        literal_candidate_count=source.literal_candidate_count,
        generated_candidate_count=source.generated_candidate_count,
        provenance_counts=source.provenance_counts,
    )


def prepared_source_matches(
    source: WindowVocabularyInput,
    prepared: PreparedBiasVocabulary,
) -> bool:
    """Compare source metadata while deliberately excluding capture timestamps."""

    return (
        source.source_candidate_words == prepared.source_candidate_words
        and source.source_window_count == prepared.source_window_count
        and source.provider_locale == prepared.provider_locale
        and source.literal_candidate_count == prepared.literal_candidate_count
        and source.generated_candidate_count == prepared.generated_candidate_count
        and source.provenance_counts == prepared.provenance_counts
    )


def captured_at_ns(captured_at_monotonic: float) -> int:
    return max(0, int(captured_at_monotonic * 1_000_000_000))


def _expand_text(
    value: str,
    provider: ContextSpokenFormProvider,
) -> _ExpandedTextTerms:
    match_tokens: list[str] = []
    seen_match_tokens: set[str] = set()
    words_with_provenance: list[tuple[str, SpokenFormProvenance]] = []
    literal_forms: list[SpokenForm] = []
    generated_forms: list[SpokenForm] = []
    for token in tokenize_context_text(value):
        provider_forms = provider.forms_for_token(token)
        forms = _ordered_forms(
            (
                SpokenForm((token,), "literal"),
                *(form for form in provider_forms if form.tokens != (token,)),
            )
        )
        literal_forms.extend(form for form in forms if form.provenance == "literal")
        generated_forms.extend(form for form in forms if form.provenance != "literal")
    for form in (*literal_forms, *generated_forms):
        for word in form.tokens:
            words_with_provenance.append((word, form.provenance))
            if word not in seen_match_tokens:
                seen_match_tokens.add(word)
                match_tokens.append(word)
    return _ExpandedTextTerms(tuple(match_tokens), tuple(words_with_provenance))


def _ordered_forms(forms: tuple[SpokenForm, ...]) -> tuple[SpokenForm, ...]:
    return tuple(
        form
        for _, form in sorted(
            enumerate(forms),
            key=lambda item: (
                SPOKEN_FORM_PROVENANCE_ORDER.index(item[1].provenance),
                item[0],
            ),
        )
    )


def _window_admission_key(
    window: WindowInfo,
    active_window: WindowRef | None,
) -> tuple[object, ...]:
    return (
        window.ref != active_window,
        window.z_order is None,
        0 if window.z_order is None else window.z_order,
        window.ref.backend,
        window.ref.opaque_id,
        tokenize_context_text(window.app_name),
        tokenize_context_text(window.title),
    )


def _provider_locale(provider: ContextSpokenFormProvider) -> str:
    locale = provider.locale
    if not isinstance(locale, str) or not locale.strip():
        raise ValueError("spoken-form provider locale must be a non-empty string")
    return locale


def _validate_max_dynamic_words(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("max_dynamic_words must be an integer")
    if value <= 0:
        raise ValueError("max_dynamic_words must be positive")


def _validate_spoken_form_metadata(
    provider_locale: str,
    literal_candidate_count: int,
    generated_candidate_count: int,
    provenance_counts: tuple[tuple[SpokenFormProvenance, int], ...],
    *,
    source_word_count: int,
) -> None:
    if not isinstance(provider_locale, str) or not provider_locale.strip():
        raise ValueError("provider_locale must be a non-empty string")
    for name, count in (
        ("literal_candidate_count", literal_candidate_count),
        ("generated_candidate_count", generated_candidate_count),
    ):
        if not isinstance(count, int) or isinstance(count, bool):
            raise TypeError(f"{name} must be an integer")
        if count < 0:
            raise ValueError(f"{name} must be non-negative")
    provenances = tuple(provenance for provenance, _ in provenance_counts)
    expected_order = tuple(
        value for value in SPOKEN_FORM_PROVENANCE_ORDER if value in provenances
    )
    if provenances != expected_order or len(provenances) != len(set(provenances)):
        raise ValueError("provenance_counts must be unique and in rule order")
    if any(
        not isinstance(count, int) or isinstance(count, bool) or count <= 0
        for _, count in provenance_counts
    ):
        raise ValueError("provenance counts must be positive integers")
    if provenance_counts:
        if sum(count for _, count in provenance_counts) != source_word_count:
            raise ValueError("provenance counts must cover every source candidate word")
        if literal_candidate_count + generated_candidate_count != source_word_count:
            raise ValueError("literal/generated counts must cover source candidate words")


def _grammar_union(
    fixed_command_words: tuple[str, ...],
    dynamic_words: tuple[str, ...],
) -> tuple[str, ...]:
    words = {word.casefold() for word in (*fixed_command_words, *dynamic_words) if word}
    words.add("[unk]")
    return tuple(sorted(words, key=lambda word: (word == "[unk]", word)))


__all__ = [
    "DEFAULT_BIAS_CONTEXT_MAX_DYNAMIC_WORDS",
    "ModelLexicon",
    "PreparedBiasVocabulary",
    "WindowRecognitionTerms",
    "WindowVocabularyInput",
    "build_window_recognition_terms",
    "captured_at_ns",
    "initial_prepared_bias_vocabulary",
    "prepare_bias_vocabulary",
    "prepared_source_matches",
    "window_recognition_terms",
    "window_vocabulary_input",
]
