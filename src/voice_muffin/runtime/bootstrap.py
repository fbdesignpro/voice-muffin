# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import logging
import os
import queue
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from voice_muffin.applications.effective import ApplicationCatalog
from voice_muffin.applications.store import ApplicationStore
from voice_muffin.audio.devices import CaptureSelection
from voice_muffin.commands.loader import PackDiagnostic
from voice_muffin.commands.model import CommandSpec, MicState
from voice_muffin.context.generation import (
    AttachedInvalidationSourceView,
    EnvironmentGenerationCounter,
)
from voice_muffin.context.model import VoiceMuffinContext
from voice_muffin.context.state_store import StateSnapshot, StateStore
from voice_muffin.core.config import (
    DEFAULT_CONFIG_PATH,
    ActionsConfig,
    AppConfig,
    ContextConfig,
    PathPolicy,
    SensitiveDebugPolicy,
    SettingsLoad,
    ShowConfig,
    load_settings,
    normalize_bias_vocabulary,
)
from voice_muffin.core.model_paths import (
    ModelLookupAttempt,
    ModelResolution,
    ModelSearchRoots,
    model_missing_components,
    resolve_model,
)
from voice_muffin.core.quality_models import (
    QUALITY_MODELS,
    QualityModelAvailability,
    QualityModelId,
    inspect_quality_model,
)
from voice_muffin.core.show_numbers import show_target_numbers
from voice_muffin.core.startup_evidence import (
    EvidenceRecord,
    model_lookup_records,
    settings_records,
)
from voice_muffin.lexicon.corrections_store import CORRECTIONS_FLUSH_TIMEOUT_S
from voice_muffin.lexicon.proposal import LexiconProposer
from voice_muffin.lexicon.proposal_worker import LexiconProposalWorker
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.platform.base import PlatformBackend
from voice_muffin.platform.caret_geometry import CaretAnchorProvider, create_caret_anchor_provider
from voice_muffin.platform.correction_chooser import (
    CorrectionChooserRenderer,
    create_correction_chooser_renderer,
)
from voice_muffin.platform.factory import create_platform_backend
from voice_muffin.platform.grid import create_grid_renderer
from voice_muffin.platform.show_hints import (
    ShowHintRenderer,
    create_show_hint_renderer,
)
from voice_muffin.platform.show_targets import ShowTargetEnumerator
from voice_muffin.platform.windows.hooks import HookStartResult
from voice_muffin.recognition.casing import build_casing_repair
from voice_muffin.recognition.correction_labels import build_correction_label_grammar
from voice_muffin.recognition.correction_numbers import build_correction_number_grammar
from voice_muffin.recognition.grammar import grammar_words_for_specs
from voice_muffin.recognition.grid import GridCodeParser
from voice_muffin.recognition.model import BiasVocabularyMode, RecognizerProfile
from voice_muffin.recognition.overlay_controls import overlay_grammar_words
from voice_muffin.recognition.overlay_navigation import (
    StickyOverlayRoute,
    overlay_navigation_grammar,
)
from voice_muffin.recognition.quality import QualityRecognitionProvider
from voice_muffin.recognition.quality_manager import QualityRecognitionManager
from voice_muffin.recognition.quality_vosk import create_vosk_quality_provider
from voice_muffin.recognition.quality_whisper import (
    create_whisper_quality_provider,
    load_whisper_quality_model,
)
from voice_muffin.recognition.show_numbers import (
    SHIPPED_TRANSIENT_SHOW_TOPOLOGY,
    build_show_number_grammar,
)
from voice_muffin.recognition.streaming import (
    ModeAwareStreamingRecognitionManager,
    StreamingRecognitionManager,
)
from voice_muffin.recognition.vosk import VoskStreamingAdapter, load_vosk_model
from voice_muffin.runtime.events import RuntimeEvent
from voice_muffin.runtime.explanation import ExplanationCollector
from voice_muffin.runtime.grid_controller import GridController
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.mixed_text import (
    MixedTextConsumer,
    RecordingMixedTextConsumer,
)
from voice_muffin.runtime.session import CommandSession, SpeechEndSource
from voice_muffin.runtime.show_controller import ShowController

BootstrapStage = Literal[
    "config",
    "packs",
    "model",
    "backend",
    "recognition",
    "quality",
    "consumer",
    "session",
]
StageStatus = Literal["started", "completed", "failed", "skipped"]

_LOGGER = logging.getLogger(__name__)

BOOTSTRAP_STAGES: tuple[BootstrapStage, ...] = (
    "config",
    "packs",
    "model",
    "backend",
    "recognition",
    "quality",
    "consumer",
    "session",
)
TERMINAL_STAGE_STATUSES: frozenset[StageStatus] = frozenset(
    {"completed", "failed", "skipped"}
)


@dataclass(frozen=True)
class BootstrapProgress:
    stage: BootstrapStage
    status: StageStatus
    detail: str | None = None
    quality_model_id: QualityModelId | None = None
    # Settings and model-lookup records reported at this stage (M138).
    evidence: tuple[EvidenceRecord, ...] = ()

    def __post_init__(self) -> None:
        if self.stage not in BOOTSTRAP_STAGES:
            raise ValueError(f"unknown bootstrap stage: {self.stage!r}")
        if self.status not in {"started", "completed", "failed", "skipped"}:
            raise ValueError(f"unknown bootstrap stage status: {self.status!r}")
        if self.detail is not None and not isinstance(self.detail, str):
            raise TypeError("bootstrap progress detail must be a string or None")


ProgressCallback = Callable[[BootstrapProgress], None]


@dataclass(frozen=True)
class EnvironmentOptions:
    config_path: Path = DEFAULT_CONFIG_PATH
    # Overrides of [commands] packs_dir and data_dir. Unlike the store-folder
    # overrides below they enter the configuration, and so its generation.
    packs_dir: Path | None = None
    command_data_dir: Path | None = None
    bias_vocabulary: str | None = None
    legacy_grammar: bool = False
    legacy_context_grammar: bool = False
    # A developer override of [lexicon] data_dir for the store folder alone;
    # it leaves the configuration, and so its generation, untouched.
    lexicon_data_dir: Path | None = None
    # Likewise for the folder holding punctuation.json.
    punctuation_data_dir: Path | None = None
    # Likewise for [applications] data_dir.
    applications_data_dir: Path | None = None
    # Called just before composition opens the user's files, so whoever holds
    # them for authoring can close its store first.
    before_store_adoption: Callable[[], None] | None = None
    # The personal settings overlay; None (direct callers, the verifier and the
    # GUI's --no-user-settings) loads the base alone (M138 P7).
    settings_path: Path | None = None
    # Where relative model paths are looked up; None keeps the launch working
    # directory rule of direct callers.
    model_roots: ModelSearchRoots | None = None
    # Rejects unsafe writable locations before any personal store opens.
    path_policy: PathPolicy | None = None
    # The GUI's acceleration panel owns CUDA through its separate decoder, so a
    # forced CUDA Whisper choice is not loaded in-process (frozen builds always).
    cuda_through_decoder: bool = False
    # Restoration reuses the exact trees the previous runtime loaded.
    pinned_models: ModelSelection | None = None


@dataclass(frozen=True)
class ModelSelection:
    """The model trees one environment resolved, decided before any construction."""

    immediate: ModelResolution
    # None when quality recognition is disabled.
    quality: ModelResolution | None = None

    def records(self) -> tuple[EvidenceRecord, ...]:
        records = model_lookup_records("immediate", self.immediate)
        if self.quality is not None:
            records += model_lookup_records("quality", self.quality)
        return records

    def paths(self) -> tuple[Path | None, Path | None]:
        return self.immediate.path, None if self.quality is None else self.quality.path


@dataclass(frozen=True)
class RuntimeEnvironment:
    config: AppConfig
    specs: tuple[CommandSpec, ...]
    pack_diagnostics: tuple[PackDiagnostic, ...]
    model: Any
    grammar_words: tuple[str, ...]
    selected_bias: BiasVocabularyMode
    quality_model: Any | None = None
    decoder: Any | None = None
    quality_unavailable_detail: str | None = None
    show_grammar_words: tuple[str, ...] = ()
    correction_grammar_words: tuple[str, ...] = ()
    quality_model_availability: tuple[QualityModelAvailability, ...] = ()
    # One store per environment: sessions come and go, the user's files do not.
    lexicon_store: LexiconStore | None = None
    # Likewise one proposal worker: its thread lives with the environment and
    # each session is only a binding of it (see close_runtime_environment).
    lexicon_worker: LexiconProposalWorker | None = None
    # The user's application settings and switch names: one writer per file.
    application_store: ApplicationStore | None = None
    # The settings snapshot this environment was built from (M138); outside
    # the configuration's identity.
    settings: SettingsLoad | None = None
    # The model trees actually loaded, for reuse decisions and restoration.
    model_selection: ModelSelection | None = None


@dataclass(frozen=True)
class SessionOptions:
    live: bool = False
    transcribe_only: bool = False
    record_mixed_text: bool = False
    event_queue: queue.Queue[RuntimeEvent] | None = None
    diagnostic_event_sink: Callable[[RuntimeEvent], None] | None = None
    public_event_policy: SensitiveDebugPolicy | None = None
    explanation_retention_floor: int | None = None
    initial_mic_state: MicState = "awake"
    # A replacement for the microphone, such as a paced recording; None keeps
    # the session's own live audio capture.
    audio_source: SpeechEndSource | None = None
    capture_selection: CaptureSelection | None = None
    key_down_observer: Callable[[int], None] | None = None
    hook_source_factory: Callable[[int], HookStartResult] | None = None

    def __post_init__(self) -> None:
        if self.live and self.record_mixed_text:
            raise ValueError("live and record_mixed_text are mutually exclusive")
        if self.public_event_policy is not None and not isinstance(self.public_event_policy, SensitiveDebugPolicy):
            raise TypeError("public_event_policy must be a SensitiveDebugPolicy or None")
        if self.initial_mic_state not in {"awake", "asleep"}:
            raise ValueError("initial_mic_state must be one of: awake, asleep")
        if (
            self.explanation_retention_floor is not None
            and (
                not isinstance(self.explanation_retention_floor, int)
                or isinstance(self.explanation_retention_floor, bool)
                or self.explanation_retention_floor <= 0
            )
        ):
            raise ValueError(
                "explanation_retention_floor must be a positive integer or None"
            )


@dataclass(frozen=True)
class SessionBundle:
    session: CommandSession
    backend: PlatformBackend
    recognition_manager: ModeAwareStreamingRecognitionManager
    quality_manager: QualityRecognitionManager
    mixed_text_mode: str
    quality_unavailable_detail: str | None
    pack_diagnostics: tuple[PackDiagnostic, ...]
    environment: RuntimeEnvironment
    show_target_enumerator: ShowTargetEnumerator
    show_hint_renderer: ShowHintRenderer
    show_controller: ShowController
    show_unavailable_detail: str | None = None
    grid_controller: GridController | None = None
    caret_anchor_provider: CaretAnchorProvider | None = None
    correction_chooser_renderer: CorrectionChooserRenderer | None = None


class BootstrapError(RuntimeError):
    """Typed failure at one composition stage, retaining its original exception."""

    def __init__(self, stage: BootstrapStage, underlying_exception: Exception) -> None:
        self.stage = stage
        self.underlying_exception = underlying_exception
        # Keep the cause inspectable so frontends never need to parse rendered text.
        self.cause = underlying_exception
        super().__init__(
            f"{stage} bootstrap failed: "
            f"{type(underlying_exception).__name__}: {underlying_exception}"
        )


class ConfigBootstrapError(BootstrapError):
    def __init__(self, underlying_exception: Exception) -> None:
        super().__init__("config", underlying_exception)


class PackBootstrapError(BootstrapError):
    def __init__(
        self,
        underlying_exception: Exception,
        diagnostics: tuple[PackDiagnostic, ...] = (),
    ) -> None:
        self.diagnostics = diagnostics
        super().__init__("packs", underlying_exception)


class ModelBootstrapError(BootstrapError):
    def __init__(self, underlying_exception: Exception) -> None:
        super().__init__("model", underlying_exception)


class BiasVocabularyBootstrapError(ModelBootstrapError):
    """Model-stage failure caused by contradictory or invalid bias options."""


class ModelLoadBootstrapError(ModelBootstrapError):
    """Model-stage failure raised specifically by the configured model loader."""


class BackendBootstrapError(BootstrapError):
    def __init__(self, underlying_exception: Exception) -> None:
        super().__init__("backend", underlying_exception)


class RecognitionBootstrapError(BootstrapError):
    def __init__(self, underlying_exception: Exception) -> None:
        super().__init__("recognition", underlying_exception)


class QualityBootstrapError(BootstrapError):
    def __init__(self, underlying_exception: Exception) -> None:
        super().__init__("quality", underlying_exception)


class ConsumerBootstrapError(BootstrapError):
    def __init__(self, underlying_exception: Exception) -> None:
        super().__init__("consumer", underlying_exception)


class SessionBootstrapError(BootstrapError):
    def __init__(self, underlying_exception: Exception) -> None:
        super().__init__("session", underlying_exception)


class _PackDiagnosticsFailure(ValueError):
    def __init__(self, diagnostics: tuple[PackDiagnostic, ...]) -> None:
        self.diagnostics = diagnostics
        error_count = sum(diagnostic.severity == "error" for diagnostic in diagnostics)
        super().__init__(f"command pack loading reported {error_count} error(s)")


def correction_lane_grammar(specs: Iterable[CommandSpec], config: AppConfig) -> tuple[str, ...]:
    """The correction lane's grammar: Grid labels in the column view, row numbers in the list."""
    chooser = config.lexicon.chooser
    if chooser.column_view:
        return build_correction_label_grammar(specs, catalog=config.number_catalog)
    return build_correction_number_grammar(
        specs,
        maximum=show_target_numbers(chooser.max_choices)[-1],
        catalog=config.number_catalog,
    )


def load_environment_settings(options: EnvironmentOptions) -> SettingsLoad:
    """Load the configuration an environment is composed from, with its evidence."""

    return load_settings(
        options.config_path,
        overlay_path=options.settings_path,
        path_policy=options.path_policy,
        punctuation_data_dir=options.punctuation_data_dir,
        command_packs_dir=options.packs_dir,
        command_data_dir=options.command_data_dir,
    )


def load_environment_config(options: EnvironmentOptions) -> AppConfig:
    """Load the configuration an environment is composed from, catalogs included."""

    return load_environment_settings(options).config


def load_runtime_environment(
    options: EnvironmentOptions,
    progress: ProgressCallback | None = None,
) -> RuntimeEnvironment:
    """Load the expensive, reusable half of the runtime composition graph."""

    _report(progress, "config", "started", str(options.config_path))
    try:
        settings = load_environment_settings(options)
    except Exception as exc:
        _report(progress, "config", "failed", _exception_detail(exc))
        raise ConfigBootstrapError(exc) from exc
    config = settings.config
    _report(
        progress,
        "config",
        "completed",
        str(options.config_path),
        quality_model_id=config.models.quality_model,
        evidence=settings_records(settings),
    )
    return compose_runtime_environment(
        config,
        options,
        progress,
        report_config=False,
        settings=settings,
    )


def compose_runtime_environment(
    config: AppConfig,
    options: EnvironmentOptions,
    progress: ProgressCallback | None = None,
    *,
    report_config: bool = True,
    reuse: RuntimeEnvironment | None = None,
    settings: SettingsLoad | None = None,
) -> RuntimeEnvironment:
    """Compose the expensive environment from a validated in-memory config.

    `reuse` is a stopped environment this one replaces: its models are kept
    while their configuration and resolved trees are the same, and its lexicon
    store and worker while nothing they were built from changed. `settings` is
    the snapshot `config` came from, retained with the environment.
    """

    if report_config:
        _report(progress, "config", "started", str(options.config_path))
        _report(
            progress,
            "config",
            "completed",
            str(options.config_path),
            quality_model_id=config.models.quality_model,
            evidence=() if settings is None else settings_records(settings),
        )

    # The configuration already read and compiled its commands (packs plus the
    # user's layer), from the same bytes its identity hashes.
    catalog = config.command_catalog
    selected_packs_dir = Path(config.commands.packs_dir) if catalog is None else catalog.root
    _report(progress, "packs", "started", str(selected_packs_dir))
    try:
        if catalog is None:
            raise RuntimeError("the configuration has no command catalog")
        load_result = catalog.load_result()
    except Exception as exc:
        _report(progress, "packs", "failed", _exception_detail(exc))
        raise PackBootstrapError(exc) from exc
    if load_result.has_errors:
        failure = _PackDiagnosticsFailure(load_result.diagnostics)
        _report(progress, "packs", "failed", str(failure))
        raise PackBootstrapError(
            failure,
            diagnostics=load_result.diagnostics,
        ) from failure
    _report(
        progress,
        "packs",
        "completed",
        f"{len(load_result.specs)} command(s) from {selected_packs_dir}",
    )

    selection = _select_models(config, options)
    model_detail = _model_progress_detail(config, selection)
    _report(progress, "model", "started", model_detail, evidence=selection.records())
    try:
        selected_bias = _select_bias_vocabulary(
            config.recognition.bias_vocabulary,
            options.bias_vocabulary,
            grammar=options.legacy_grammar,
            context_grammar=options.legacy_context_grammar,
        )
    except ValueError as exc:
        _report(progress, "model", "failed", _exception_detail(exc))
        raise BiasVocabularyBootstrapError(exc) from exc
    try:
        grammar_words = grammar_words_for_specs(
            load_result.specs,
            directive_catalog=config.directive_catalog,
            number_catalog=config.number_catalog,
        )
        show_grammar_words = overlay_grammar_words(build_show_number_grammar(
            config.number_catalog,
            maximum=show_target_numbers(config.show.max_targets)[-1],
        ), load_result.specs)
        correction_grammar_words = correction_lane_grammar(load_result.specs, config)
    except Exception as exc:
        _report(progress, "model", "failed", _exception_detail(exc))
        raise ModelBootstrapError(exc) from exc
    try:
        if reuse is not None and _same_models(reuse, config, selection):
            model = reuse.model
            quality_model = reuse.quality_model
            quality_unavailable_detail = reuse.quality_unavailable_detail
        else:
            # An unavailable immediate model fails the model stage, naming
            # every place it was looked for.
            model = load_vosk_model(config, model_path=selection.immediate.require())
            quality_model, quality_unavailable_detail = _load_quality_model(
                config,
                model,
                selection,
                cuda_through_decoder=options.cuda_through_decoder,
            )
    except Exception as exc:
        _report(progress, "model", "failed", _exception_detail(exc))
        raise ModelLoadBootstrapError(exc) from exc
    _report(progress, "model", "completed", model_detail)

    reuse_lexicon = reuse is not None and _same_lexicon(reuse, config)
    reuse_applications = reuse is not None and _same_applications(reuse, config)
    if reuse is not None and not reuse_lexicon:
        # Closes everything the previous environment owned, its applications too.
        _hand_off_lexicon(reuse)
        reuse_applications = False
    elif reuse is not None and not reuse_applications:
        previous_applications = getattr(reuse, "application_store", None)
        if previous_applications is not None:
            previous_applications.close()
    if options.before_store_adoption is not None:
        options.before_store_adoption()
    if reuse is not None and reuse_lexicon:
        lexicon_store, lexicon_worker = reuse.lexicon_store, reuse.lexicon_worker
    else:
        lexicon_store, lexicon_worker = _open_lexicon(config, options)
    application_store = (
        reuse.application_store
        if reuse is not None and reuse_applications
        else ApplicationStore.from_app_config(config, data_dir=options.applications_data_dir)
    )
    return RuntimeEnvironment(
        config=config,
        specs=load_result.specs,
        pack_diagnostics=load_result.diagnostics,
        model=model,
        grammar_words=grammar_words,
        selected_bias=selected_bias,
        quality_model=quality_model,
        quality_unavailable_detail=quality_unavailable_detail,
        show_grammar_words=show_grammar_words,
        correction_grammar_words=correction_grammar_words,
        quality_model_availability=_availability(config, options.model_roots, selection),
        lexicon_store=lexicon_store,
        lexicon_worker=lexicon_worker,
        application_store=application_store,
        settings=settings,
        model_selection=selection,
    )


def recompose_runtime_environment(
    previous: RuntimeEnvironment,
    config: AppConfig,
    options: EnvironmentOptions,
    progress: ProgressCallback | None = None,
    *,
    settings: SettingsLoad | None = None,
) -> RuntimeEnvironment:
    """Rebuild a stopped environment for a validated configuration it should now use."""

    return compose_runtime_environment(
        config, options, progress, reuse=previous, settings=settings
    )


def _select_models(config: AppConfig, options: EnvironmentOptions) -> ModelSelection:
    """Resolve the immediate and enabled quality trees before any construction."""

    pinned = options.pinned_models
    if pinned is not None:
        # Restoration: the same trees the previous runtime loaded, never a
        # newly complete copy found elsewhere.
        return ModelSelection(
            _repin(pinned.immediate),
            None if pinned.quality is None else _repin(pinned.quality),
        )
    roots = options.model_roots
    immediate = resolve_model(config.models.vosk_small_path, "vosk", roots)
    quality = None
    if config.recognition.quality.enabled:
        selected = config.models.selected_definition
        quality = resolve_model(config.models.selected_path, selected.provider_id, roots,
                                use=True, managed=selected.model_id == "whisper-small")
    return ModelSelection(immediate, quality)


def _repin(resolution: ModelResolution) -> ModelResolution:
    selected = resolution.selected
    if selected is None:
        return resolution
    if resolution.lease is not None:
        # Rollback retains the old reader even if a repair moved the marker.
        checked = resolution.lease.recheck()
        attempt = ModelLookupAttempt(selected.origin, checked.path, checked.result,
                                     checked.missing, checked.error)
        return ModelResolution(resolution.configured, resolution.provider, (attempt,), checked.lease)
    try:
        missing = model_missing_components(resolution.provider, selected.path)
    except OSError as exc:
        attempt = ModelLookupAttempt(
            selected.origin, selected.path, "inaccessible", error=f"{type(exc).__name__}: {exc}"
        )
    else:
        attempt = ModelLookupAttempt(
            selected.origin,
            selected.path,
            "selected" if not missing else "missing" if missing == ("model directory",)
            else "incomplete",
            missing,
        )
    return ModelResolution(resolution.configured, resolution.provider, (attempt,))


def _availability(
    config: AppConfig,
    roots: ModelSearchRoots | None,
    selection: ModelSelection,
) -> tuple[QualityModelAvailability, ...]:
    """Catalog availability; the running quality model keeps its own decision."""

    records = []
    quality = selection.quality
    for definition in QUALITY_MODELS:
        if quality is not None and definition.model_id == config.models.quality_model:
            # A fresh scan must not relabel the leased tree that actually loads.
            record = QualityModelAvailability(
                model_id=definition.model_id,
                display_name=definition.display_name,
                language=definition.language,
                configured_path=quality.configured,
                available=quality.available,
                missing_components=quality.missing_components,
                selected_path=None if quality.path is None else str(quality.path),
                attempts=quality.attempts,
            )
        else:
            record = inspect_quality_model(definition, config.models.path_for(definition.model_id), roots)
        records.append(record)
    return tuple(records)


def inspect_model_choice(
    config: AppConfig,
    model_id: QualityModelId,
    roots: ModelSearchRoots | None,
) -> QualityModelAvailability:
    """The confirmation rescan of one menu choice, with the runtime's own roots."""

    from voice_muffin.core.quality_models import quality_model_definition

    return inspect_quality_model(
        quality_model_definition(model_id), config.models.path_for(model_id), roots
    )


def _open_lexicon(
    config: AppConfig, options: EnvironmentOptions
) -> tuple[LexiconStore, LexiconProposalWorker]:
    store = LexiconStore.from_app_config(config, data_dir=options.lexicon_data_dir)
    return store, LexiconProposalWorker(
        LexiconProposer(
            config.lexicon,
            common_words=config.common_words,
            stopwords=config.stopwords.words,
            sound_alikes=config.sound_alikes,
        ),
        # Read per task: the service belongs to whichever session is bound.
        service_source=lambda: store.pronunciation_service,
        snapshot_source=store.snapshot,
        # Learned-phone refresh results merge by key, one publication per pass.
        learned_refresh_sink=store.merge_learned_phones,
    )


def _same_models(
    previous_environment: RuntimeEnvironment,
    config: AppConfig,
    selection: ModelSelection,
) -> bool:
    previous = previous_environment.config
    previous_selection = getattr(previous_environment, "model_selection", None)
    return (
        previous.models == config.models
        and previous.whisper == config.whisper
        and previous.audio == config.audio
        and previous.recognition.quality == config.recognition.quality
        # A newly complete personal copy changes the answer for the same strings.
        and previous_selection is not None
        and _same_tree_paths(previous_selection.paths(), selection.paths())
    )


def _same_tree_paths(
    left: tuple[Path | None, Path | None], right: tuple[Path | None, Path | None]
) -> bool:
    return all(
        (a is None and b is None) or (a is not None and b is not None and _same_tree(a, b))
        for a, b in zip(left, right, strict=True)
    )


def _same_tree(left: Path, right: Path) -> bool:
    try:
        return os.path.normcase(str(left.resolve())) == os.path.normcase(str(right.resolve()))
    except OSError:
        return os.path.normcase(str(left)) == os.path.normcase(str(right))


def _same_lexicon(previous: RuntimeEnvironment, config: AppConfig) -> bool:
    """Whether everything the store and the worker were built from is unchanged."""

    store, before = previous.lexicon_store, previous.config
    return (
        store is not None
        and previous.lexicon_worker is not None
        and not store.closed
        and before.lexicon == config.lexicon
        and before.directives.locale == config.directives.locale
        and before.stopwords.semantic_digest == config.stopwords.semantic_digest
        and before.word_frequencies.semantic_digest == config.word_frequencies.semantic_digest
        # The worker warms this list; compared by its header, which names the body.
        and before.sound_alikes == config.sound_alikes
        # The store resolves user references against the shipped categories,
        # which are not part of the catalog's semantic identity.
        and before.replacement_catalog.identity == config.replacement_catalog.identity
        and before.replacement_catalog.layout == config.replacement_catalog.layout
    )


def _same_applications(previous: RuntimeEnvironment, config: AppConfig) -> bool:
    """Whether the store was built from the same folder and built-in entries."""

    store, before = getattr(previous, "application_store", None), previous.config
    return (
        store is not None
        and not store.closed
        and before.applications == config.applications
        and before.application_catalog.semantic_digest
        == config.application_catalog.semantic_digest
    )


def _hand_off_lexicon(previous: RuntimeEnvironment) -> None:
    """Close the old owner before its replacement opens the same files."""

    store = previous.lexicon_store
    if store is not None and not store.closed and not store.flush(CORRECTIONS_FLUSH_TIMEOUT_S):
        status = store.corrections_status()
        raise RuntimeError(
            "learned corrections could not be saved before the lexicon was handed over: "
            f"{status.last_error or 'flush timed out'}"
        )
    close_runtime_environment(previous)


def close_runtime_environment(environment: RuntimeEnvironment) -> bool:
    """Release what an environment owns beyond its sessions, without joining.

    Called where a frontend drops or replaces an environment. The proposal
    worker's thread may be inside a native call that cannot be cut short, so
    it is abandoned rather than joined; later submissions return `disabled`.
    """

    # Read tolerantly: frontends' test doubles stand in for the environment.
    applications = getattr(environment, "application_store", None)
    if applications is not None:
        applications.close()
    worker = getattr(environment, "lexicon_worker", None)
    if worker is not None:
        worker.close()
    store = getattr(environment, "lexicon_store", None)
    # Learned corrections are saved asynchronously; give the newest snapshot a
    # bounded chance to reach disk, then fence the writer so a replacement
    # environment's store is the only one writing.
    if store is not None and not store.close(CORRECTIONS_FLUSH_TIMEOUT_S):
        status = store.corrections_status()
        _LOGGER.warning(
            "learned corrections not fully saved at close: revision %s, saved %s, %s",
            status.revision,
            status.saved_revision,
            status.last_error or "flush timed out",
        )
        return False
    return True


def build_session(
    environment: RuntimeEnvironment,
    options: SessionOptions,
    progress: ProgressCallback | None = None,
) -> SessionBundle:
    """Build one fresh, independently startable session from a retained environment."""

    _report(progress, "backend", "started", "live" if options.live else "dry-run")
    try:
        backend = _make_backend(
            options.live,
            environment.config.context,
            environment.config.actions,
            environment.config.show,
            key_down_observer=options.key_down_observer,
            hook_source_factory=options.hook_source_factory,
        )
    except Exception as exc:
        _report(progress, "backend", "failed", _exception_detail(exc))
        raise BackendBootstrapError(exc) from exc
    _report(progress, "backend", "completed", "live" if options.live else "dry-run")

    _report(progress, "recognition", "started", environment.selected_bias)
    try:
        recognition_manager = _make_recognition_manager(
            environment.config,
            environment.model,
            environment.grammar_words,
            environment.selected_bias,
            specs=environment.specs,
            show_grammar_words=(
                environment.show_grammar_words
                or build_show_number_grammar(
                    environment.config.number_catalog,
                    maximum=show_target_numbers(environment.config.show.max_targets)[-1],
                )
            ),
            correction_grammar_words=environment.correction_grammar_words,
        )
    except Exception as exc:
        _report(progress, "recognition", "failed", _exception_detail(exc))
        raise RecognitionBootstrapError(exc) from exc
    _report(
        progress,
        "recognition",
        "completed",
        ",".join(recognition_manager.configured_sources),
    )

    _report(progress, "quality", "started")
    quality_provider: QualityRecognitionProvider | None = None
    decoder = getattr(environment, "decoder", None)
    quality_unavailable = None if decoder else environment.quality_unavailable_detail
    try:
        if (
            environment.config.recognition.quality.enabled
            and quality_unavailable is None
        ):
            try:
                quality_provider = decoder.provider() if decoder else _create_quality_provider(environment)
            except Exception as exc:  # noqa: BLE001
                # Provider factories are plugin boundaries; any failure must retain
                # the immediate general fallback.
                quality_unavailable = _exception_detail(exc)
        quality_manager = _make_quality_manager(
            environment.config,
            quality_provider,
            unavailable_detail=quality_unavailable,
        )
        quality_diagnostics = quality_manager.diagnostics()
    except Exception as exc:
        _report(progress, "quality", "failed", _exception_detail(exc))
        raise QualityBootstrapError(exc) from exc
    if not environment.config.recognition.quality.enabled:
        _report(progress, "quality", "skipped", "disabled")
    elif quality_unavailable is not None:
        _report(progress, "quality", "skipped", quality_unavailable)
    else:
        _report(
            progress,
            "quality",
            "completed",
            quality_diagnostics.provider_id or quality_diagnostics.policy_status,
        )

    _report(progress, "consumer", "started")
    mixed_text_consumer: MixedTextConsumer | None = None
    mixed_text_mode = "unavailable"
    application_store = getattr(environment, "application_store", None)
    shipped_applications = ApplicationCatalog.from_builtin(environment.config.application_catalog)

    def applications() -> ApplicationCatalog:
        # The store's entries as they are now; each utterance reads them once.
        if application_store is None:
            return shipped_applications
        return application_store.snapshot().catalog

    try:
        if not options.transcribe_only and options.record_mixed_text:
            mixed_text_consumer = RecordingMixedTextConsumer(
                insertion_policy=environment.config.insertion_policy,
                transcription_guidelines=environment.config.transcription_guidelines,
                configuration_generation=environment.config.configuration_generation,
                max_render_chars=environment.config.transcription.max_render_chars,
                spoken_punctuation_catalog=environment.config.spoken_punctuation_catalog,
                number_catalog=environment.config.number_catalog,
                replacement_catalog=environment.config.replacement_catalog,
                lexicon_store=environment.lexicon_store,
                lexicon_worker=environment.lexicon_worker,
                applications=applications,
            )
            mixed_text_mode = "recording"
        elif not options.transcribe_only:
            live_consumer = LiveMixedTextConsumer(
                environment.config,
                backend.info(),
                lexicon_store=environment.lexicon_store,
                lexicon_worker=environment.lexicon_worker,
                applications=applications,
            )
            mixed_text_consumer = live_consumer
            mixed_text_mode = live_consumer.execution_mode
    except Exception as exc:
        _report(progress, "consumer", "failed", _exception_detail(exc))
        raise ConsumerBootstrapError(exc) from exc
    if options.transcribe_only:
        _report(progress, "consumer", "skipped", "transcribe-only")
    else:
        _report(progress, "consumer", "completed", mixed_text_mode)

    _report(progress, "session", "started")
    try:
        generation = EnvironmentGenerationCounter()
        show_input_observation = AttachedInvalidationSourceView(generation)
        # Progressive Show capture crosses the activating utterance commit. Use
        # native UI/input invalidations here so that synthetic transaction bumps
        # do not make every otherwise-stable background continuation stale.
        show_generation_sampler = show_input_observation.generation
        show_target_enumerator = backend.create_show_target_enumerator(
            environment.config.show,
            generation_sampler=show_generation_sampler,
            input_source=show_input_observation,
        )
        show_hint_renderer = create_show_hint_renderer(
            environment.config.show,
            font_scale_multipliers=(
                environment.config.overlay_font.show_scale_multipliers
            ),
            live=options.live,
        )
        show_controller = ShowController(
            environment.config.show,
            show_target_enumerator,
            show_hint_renderer,
            generation_sampler=show_generation_sampler,
            input_source=show_input_observation,
        )
        grid_controller = GridController(
            environment.config.grid,
            create_grid_renderer(
                enabled=environment.config.grid.enabled,
                live=options.live,
            ),
            font_scale_multipliers=(
                environment.config.overlay_font.grid_scale_multipliers
            ),
        )
        caret_anchor_provider = create_caret_anchor_provider(
            environment.config.context, live=options.live,
        )
        correction_chooser_renderer = create_correction_chooser_renderer(
            environment.config.lexicon.chooser, live=options.live,
        )
        renderer_diagnostics = show_hint_renderer.diagnostics()
        enumerator_available_value = show_target_enumerator.available
        enumerator_available = (
            bool(enumerator_available_value())
            if callable(enumerator_available_value)
            else bool(enumerator_available_value)
        )
        show_unavailable_detail = None
        if not enumerator_available:
            show_unavailable_detail = "show target enumeration unavailable"
        elif not renderer_diagnostics.available:
            show_unavailable_detail = (
                renderer_diagnostics.last_error or "show hint renderer unavailable"
            )
        explanation_collector: ExplanationCollector | None = None
        if options.explanation_retention_floor is not None:
            explanation = environment.config.explanation
            # GUI retention counts admitted cards, while the collector counts every
            # utterance. The caller-provided floor keeps filtered noise from evicting
            # a still-visible card without changing the configured queue/entry caps.
            explanation_collector = ExplanationCollector(
                retention_count=max(
                    explanation.retention_count,
                    options.explanation_retention_floor,
                ),
                entry_cap=explanation.entry_cap,
                pending_event_queue_bound=(
                    explanation.pending_event_queue_bound
                ),
            )
        initial_state = StateSnapshot(
            voice_muffin=VoiceMuffinContext(mic_state=options.initial_mic_state)
        )
        session = CommandSession(
            environment.config,
            environment.specs,
            backend,
            audio_source=options.audio_source,
            capture_selection=options.capture_selection,
            transcribe_only=options.transcribe_only,
            event_queue=options.event_queue,
            recognition_manager=recognition_manager,
            quality_manager=quality_manager,
            mixed_text_consumer=mixed_text_consumer,
            diagnostic_event_sink=options.diagnostic_event_sink,
            public_event_policy=options.public_event_policy,
            explanation_collector=explanation_collector,
            generation=generation,
            state_store=StateStore(
                recent_actions_history=(
                    environment.config.context.recent_actions_history
                ),
                initial_state=initial_state,
            ),
            show_controller=show_controller,
            grid_controller=grid_controller,
            lexicon_store=environment.lexicon_store,
            lexicon_worker=environment.lexicon_worker,
            application_store=application_store,
            caret_anchor_provider=caret_anchor_provider,
            correction_chooser_renderer=correction_chooser_renderer,
        )
    except Exception as exc:
        _report(progress, "session", "failed", _exception_detail(exc))
        raise SessionBootstrapError(exc) from exc
    _report(progress, "session", "completed")

    return SessionBundle(
        session=session,
        backend=backend,
        recognition_manager=recognition_manager,
        quality_manager=quality_manager,
        mixed_text_mode=mixed_text_mode,
        quality_unavailable_detail=quality_unavailable,
        pack_diagnostics=environment.pack_diagnostics,
        environment=environment,
        show_target_enumerator=show_target_enumerator,
        show_hint_renderer=show_hint_renderer,
        show_controller=show_controller,
        show_unavailable_detail=show_unavailable_detail,
        grid_controller=grid_controller,
        caret_anchor_provider=caret_anchor_provider,
        correction_chooser_renderer=correction_chooser_renderer,
    )


def _load_quality_model(
    config: AppConfig,
    immediate_model: object,
    selection: ModelSelection,
    *,
    cuda_through_decoder: bool = False,
) -> tuple[object | None, str | None]:
    quality = config.recognition.quality
    if not quality.enabled:
        return None, None
    provider_id = config.models.selected_definition.provider_id
    registration = _QUALITY_PROVIDER_REGISTRATIONS.get(provider_id)
    if registration is None:
        raise ValueError(f"unsupported quality provider: {provider_id!r}")
    resolution = selection.quality
    try:
        if resolution is None:
            raise RuntimeError("quality model lookup did not run")
        quality_path = resolution.require()
        # The packaged GUI loads the CPU-only R1 engine. Only a verified peer may use CUDA;
        # a source-checkout GUI follows the same rule so the panel can be tested there.
        import sys
        if ((getattr(sys, "frozen", False) or cuda_through_decoder) and provider_id == "whisper"
                and config.whisper.device == "cuda"):
            return None, "Forced CUDA requires enabling acceleration for this model."
        return registration.load_model(
            config, immediate_model, quality_path, selection.immediate.require()
        ), None
    except Exception as exc:  # noqa: BLE001
        # Model constructors and warm-ups are optional plugin boundaries; any
        # failure must retain the immediate general fallback.
        return None, _quality_load_failure_detail(provider_id, exc)


def _load_vosk_quality_model(
    config: AppConfig,
    immediate_model: object,
    quality_path: Path,
    immediate_path: Path,
) -> object:
    # Share the immediate model only when both roles resolved to one tree.
    if _same_tree(quality_path, immediate_path):
        return immediate_model
    return load_vosk_model(config, model_path=quality_path)


def _load_whisper_quality_model(
    config: AppConfig,
    immediate_model: object,
    quality_path: Path,
    immediate_path: Path,
) -> object:
    del immediate_model, immediate_path
    return load_whisper_quality_model(config, model_path=quality_path)


def _create_quality_provider(
    environment: RuntimeEnvironment,
) -> QualityRecognitionProvider:
    provider_id = environment.config.models.selected_definition.provider_id
    registration = _QUALITY_PROVIDER_REGISTRATIONS.get(provider_id)
    if registration is None:
        raise ValueError(f"unsupported quality provider: {provider_id!r}")
    return registration.create_provider(environment)


def _selected_paths(environment: RuntimeEnvironment) -> tuple[Path | None, Path | None]:
    selection = getattr(environment, "model_selection", None)
    return (None, None) if selection is None else selection.paths()


def _create_vosk_quality_provider(
    environment: RuntimeEnvironment,
) -> QualityRecognitionProvider:
    immediate_path, quality_path = _selected_paths(environment)
    if environment.quality_model is None:
        return create_vosk_quality_provider(
            environment.config,
            shared_immediate_model=environment.model,
            immediate_path=immediate_path,
            quality_path=quality_path,
        )
    return create_vosk_quality_provider(
        environment.config,
        shared_immediate_model=environment.model,
        model_loader=lambda _config: _retained_quality_model(environment),
        immediate_path=immediate_path,
        quality_path=quality_path,
    )


def _create_whisper_quality_provider(
    environment: RuntimeEnvironment,
) -> QualityRecognitionProvider:
    return create_whisper_quality_provider(
        environment.config,
        _retained_quality_model(environment),
    )


def _retained_quality_model(environment: RuntimeEnvironment) -> object:
    model = environment.quality_model
    if model is None:
        raise RuntimeError("retained quality model is unavailable")
    return model


def _model_progress_detail(config: AppConfig, selection: ModelSelection) -> str:
    """Progress text naming the configured paths and, once known, the chosen trees."""

    def located(configured: str, resolution: ModelResolution | None) -> str:
        path = None if resolution is None else resolution.path
        if path is None or str(path) == configured:
            return configured
        return f"{configured} ({path})"

    immediate_path = located(config.models.vosk_small_path, selection.immediate)
    quality = config.recognition.quality
    if not quality.enabled:
        return immediate_path
    selected = config.models.selected_definition
    quality_path = located(config.models.selected_path, selection.quality)
    if selected.provider_id == "whisper":
        return (
            f"immediate={immediate_path}; "
            f"quality={selected.model_id}:{quality_path} (Whisper load and warm-up)"
        )
    if selection.quality is not None and _same_tree_paths(
        (selection.immediate.path, None), (selection.quality.path, None)
    ) and selection.immediate.path is not None:
        return immediate_path
    return f"immediate={immediate_path}; quality={selected.model_id}:{quality_path}"


def _quality_load_failure_detail(provider_id: str, exc: Exception) -> str:
    detail = _exception_detail(exc)
    if provider_id != "whisper":
        return detail
    guidance: list[str] = []
    if "whisper' extra" not in detail and "whisper extra" not in detail:
        guidance.append(
            "install the 'whisper' extra with `python -m pip install -e .[whisper]`"
        )
    if "fetch_whisper_model" not in detail:
        guidance.append(
            "fetch or repair the local model with "
            "`.\\.venv\\Scripts\\python.exe -m "
            "voice_muffin.devtools.fetch_whisper_model <name>`"
        )
    return detail if not guidance else f"{detail}; {'; '.join(guidance)}"


@dataclass(frozen=True)
class _QualityProviderRegistration:
    # (config, immediate model, selected quality tree, selected immediate tree)
    load_model: Callable[[AppConfig, object, Path, Path], object]
    create_provider: Callable[[RuntimeEnvironment], QualityRecognitionProvider]


_QUALITY_PROVIDER_REGISTRATIONS = {
    "vosk": _QualityProviderRegistration(
        _load_vosk_quality_model,
        _create_vosk_quality_provider,
    ),
    "whisper": _QualityProviderRegistration(
        _load_whisper_quality_model,
        _create_whisper_quality_provider,
    ),
}


def _make_recognition_manager(
    config: AppConfig,
    model: object,
    grammar_words: tuple[str, ...],
    bias_vocabulary: BiasVocabularyMode,
    *,
    show_grammar_words: tuple[str, ...] | None = None,
    correction_grammar_words: tuple[str, ...] | None = None,
    specs: tuple[CommandSpec, ...] = (),
) -> ModeAwareStreamingRecognitionManager:
    selected_show_grammar = (
        build_show_number_grammar(
            config.number_catalog,
            maximum=show_target_numbers(config.show.max_targets)[-1],
        )
        if show_grammar_words is None
        else show_grammar_words
    )
    selected_show_grammar = overlay_grammar_words(selected_show_grammar, specs)

    def overlay_grammars(
        base: tuple[str, ...], route: StickyOverlayRoute,
    ) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        if not config.commands.overlay_navigation_enabled:
            return None
        return base, overlay_navigation_grammar(base, specs, route, config.number_catalog)

    selected_correction_grammar = (
        correction_lane_grammar(specs, config)
        if correction_grammar_words is None else correction_grammar_words
    )
    casing_repair = build_casing_repair(
        config.casing_lexicon,
        enabled=config.recognition.casing.enabled,
    )
    general = StreamingRecognitionManager(
        VoskStreamingAdapter(
            model,
            config.audio.sample_rate,
            expected_channels=config.audio.channels,
            expected_sample_width_bytes=config.audio.sample_width_bytes,
        ),
        RecognizerProfile(
            source="general",
            sample_rate=config.audio.sample_rate,
            channels=config.audio.channels,
            sample_width_bytes=config.audio.sample_width_bytes,
        ),
        finalize_timeout_ms=config.recognition.stream_finalize_timeout_ms,
        casing_repair=casing_repair,
    )
    lanes = [general]
    if bias_vocabulary != "off":
        lanes.append(
            StreamingRecognitionManager(
                VoskStreamingAdapter(
                    model,
                    config.audio.sample_rate,
                    expected_channels=config.audio.channels,
                    expected_sample_width_bytes=config.audio.sample_width_bytes,
                ),
                RecognizerProfile(
                    source="command_bias",
                    sample_rate=config.audio.sample_rate,
                    channels=config.audio.channels,
                    sample_width_bytes=config.audio.sample_width_bytes,
                ),
                finalize_timeout_ms=config.recognition.stream_finalize_timeout_ms,
                bias_vocabulary_mode=bias_vocabulary,
                fixed_bias_words=grammar_words,
                bias_context_max_dynamic_words=(
                    config.recognition.bias_context_max_dynamic_words
                ),
                overflow_status="source_overloaded",
                casing_repair=casing_repair,
            )
        )
    lanes.append(
        StreamingRecognitionManager(
            VoskStreamingAdapter(
                model,
                config.audio.sample_rate,
                expected_channels=config.audio.channels,
                expected_sample_width_bytes=config.audio.sample_width_bytes,
                grammar=selected_show_grammar,
            ),
            RecognizerProfile(
                source="show_number",
                sample_rate=config.audio.sample_rate,
                channels=config.audio.channels,
                sample_width_bytes=config.audio.sample_width_bytes,
            ),
            finalize_timeout_ms=config.recognition.stream_finalize_timeout_ms,
            overflow_status="source_overloaded",
            overlay_grammars=overlay_grammars(selected_show_grammar, "show_sticky"),
        )
    )
    lanes.append(StreamingRecognitionManager(
        VoskStreamingAdapter(
            model, config.audio.sample_rate,
            expected_channels=config.audio.channels,
            expected_sample_width_bytes=config.audio.sample_width_bytes,
            grammar=selected_correction_grammar,
        ),
        RecognizerProfile(
            source="correction_number",
            sample_rate=config.audio.sample_rate,
            channels=config.audio.channels,
            sample_width_bytes=config.audio.sample_width_bytes,
        ),
        finalize_timeout_ms=config.recognition.stream_finalize_timeout_ms,
        overflow_status="source_overloaded",
    ))
    if config.grid.enabled:
        grid_grammar = overlay_grammar_words(GridCodeParser(config.number_catalog).grammar(), specs)
        lanes.append(StreamingRecognitionManager(
            VoskStreamingAdapter(
                model, config.audio.sample_rate,
                expected_channels=config.audio.channels,
                expected_sample_width_bytes=config.audio.sample_width_bytes,
                grammar=grid_grammar,
            ),
            RecognizerProfile(source="grid_label", sample_rate=config.audio.sample_rate,
                              channels=config.audio.channels,
                              sample_width_bytes=config.audio.sample_width_bytes),
            finalize_timeout_ms=config.recognition.stream_finalize_timeout_ms,
            overflow_status="source_overloaded",
            overlay_grammars=overlay_grammars(grid_grammar, "grid_sticky"),
        ))
    return ModeAwareStreamingRecognitionManager(
        tuple(lanes),
        bias_vocabulary_mode=bias_vocabulary,
        transient_general_safety_veto=(
            SHIPPED_TRANSIENT_SHOW_TOPOLOGY == "general_safety_veto"
        ),
    )


def _make_quality_manager(
    config: AppConfig,
    provider: QualityRecognitionProvider | None,
    *,
    unavailable_detail: str | None = None,
) -> QualityRecognitionManager:
    quality = config.recognition.quality
    selected = config.models.selected_definition
    return QualityRecognitionManager(
        provider,
        RecognizerProfile(
            source="general",
            sample_rate=config.audio.sample_rate,
            channels=config.audio.channels,
            sample_width_bytes=config.audio.sample_width_bytes,
        ),
        enabled=quality.enabled,
        eager_local=quality.eager_local,
        eager_remote=quality.eager_remote,
        remote_audio_consent=quality.remote_audio_consent,
        fast_finalize_timeout_ms=selected.fast_finalize_timeout_ms,
        payload_finalize_timeout_ms=selected.payload_finalize_timeout_ms,
        payload_lead_in_ms=quality.payload_lead_in_ms,
        payload_replay_chunk_ms=quality.payload_replay_chunk_ms,
        frame_queue_capacity=quality.frame_queue_capacity,
        unavailable_detail=unavailable_detail,
        casing_repair=build_casing_repair(
            config.casing_lexicon,
            enabled=config.recognition.casing.enabled,
        ),
    )


def _make_backend(
    live: bool,
    context_config: ContextConfig,
    actions_config: ActionsConfig = ActionsConfig(),
    show_config: ShowConfig | None = None,
    *,
    key_down_observer: Callable[[int], None] | None = None,
    hook_source_factory: Callable[[int], HookStartResult] | None = None,
) -> PlatformBackend:
    if show_config is None:
        return create_platform_backend(
            live=live,
            context_config=context_config,
            actions_config=actions_config,
            key_down_observer=key_down_observer,
            hook_source_factory=hook_source_factory,
        )
    return create_platform_backend(
        live=live,
        context_config=context_config,
        actions_config=actions_config,
        show_config=show_config,
        key_down_observer=key_down_observer,
        hook_source_factory=hook_source_factory,
    )


def _select_bias_vocabulary(
    configured: BiasVocabularyMode,
    explicit: str | None,
    *,
    grammar: bool,
    context_grammar: bool,
) -> BiasVocabularyMode:
    legacy_count = int(grammar) + int(context_grammar)
    if legacy_count > 1:
        raise ValueError("--grammar and --context-grammar cannot be combined")
    if explicit is not None and legacy_count:
        raise ValueError(
            "--bias-vocabulary cannot be combined with deprecated grammar flags"
        )
    if explicit is not None:
        return normalize_bias_vocabulary(explicit)
    if grammar:
        return "command"
    if context_grammar:
        return "command_plus_context"
    return configured


def _report(
    callback: ProgressCallback | None,
    stage: BootstrapStage,
    status: StageStatus,
    detail: str | None = None,
    *,
    quality_model_id: QualityModelId | None = None,
    evidence: tuple[EvidenceRecord, ...] = (),
) -> None:
    if callback is not None:
        callback(BootstrapProgress(stage, status, detail, quality_model_id, evidence))


def _exception_detail(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


__all__ = [
    "BOOTSTRAP_STAGES",
    "TERMINAL_STAGE_STATUSES",
    "BackendBootstrapError",
    "BiasVocabularyBootstrapError",
    "BootstrapError",
    "BootstrapProgress",
    "BootstrapStage",
    "ConfigBootstrapError",
    "ConsumerBootstrapError",
    "EnvironmentOptions",
    "ModelBootstrapError",
    "ModelLoadBootstrapError",
    "ModelSelection",
    "PackBootstrapError",
    "ProgressCallback",
    "QualityBootstrapError",
    "RecognitionBootstrapError",
    "RuntimeEnvironment",
    "SessionBootstrapError",
    "SessionBundle",
    "SessionOptions",
    "StageStatus",
    "build_session",
    "close_runtime_environment",
    "compose_runtime_environment",
    "inspect_model_choice",
    "load_environment_config",
    "load_environment_settings",
    "load_runtime_environment",
    "recompose_runtime_environment",
]
