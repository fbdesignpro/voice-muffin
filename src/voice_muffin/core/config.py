# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

from voice_muffin.core.events import AudioFormat
from voice_muffin.core.grid import (
    DEFAULT_FONT_SCALE_MULTIPLIERS,
    GRID_ALPHABET,
    GRID_FONT_SIZE_PX,
    GRID_LABEL_BACKGROUND_ALPHA,
    GRID_LABEL_BACKGROUND_COLOR,
    GRID_LABEL_TEXT_COLOR,
    FontScaleMultipliers,
    normalize_font_scale_multipliers,
)
from voice_muffin.core.model_paths import ModelSearchRoots
from voice_muffin.core.overlay_colors import validate_label_style
from voice_muffin.core.quality_models import (
    QUALITY_MODELS,
    QualityModelAvailability,
    QualityModelDefinition,
    QualityModelId,
    inspect_quality_model,
    normalize_quality_model_id,
    quality_model_definition,
)
from voice_muffin.core.settings_overlay import (
    SettingsOverride,
    decode_toml,
    merge_mappings,
    overlay_overrides,
    read_overlay_bytes,
)
from voice_muffin.directives.catalog import (
    DEFAULT_DIRECTIVE_CATALOG_PATH,
    DirectiveCatalog,
    load_default_directive_catalog,
    load_directive_catalog,
)
from voice_muffin.phonetics.config import PhoneticsConfig

if TYPE_CHECKING:
    from voice_muffin.applications.catalog import BuiltinApplicationCatalog
    from voice_muffin.commands.user_layer import CommandCatalog
    from voice_muffin.insertion.model import InsertionPolicyConfiguration
    from voice_muffin.lexicon.common_words import WordList
    from voice_muffin.lexicon.sound_alikes import SoundAlikes
    from voice_muffin.lexicon.word_frequencies import WordFrequencies
    from voice_muffin.number_parsing import NumberCatalog
    from voice_muffin.phonetics.sound_distance import PhoneDistances
    from voice_muffin.recognition.casing import CasingLexicon
    from voice_muffin.transcription.homophones import HomophoneCatalog
    from voice_muffin.transcription.model import (
        TranscriptionGuidelineConfiguration,
    )
    from voice_muffin.transcription.punctuation import SpokenPunctuationCatalog
    from voice_muffin.transcription.replacements import ReplacementCatalog

BiasVocabularyMode: TypeAlias = Literal["off", "command", "command_plus_context"]
QualityLateResultPolicy: TypeAlias = Literal["discard"]
SemanticTextStrategy: TypeAlias = Literal[
    "best_available",
    "uia_only",
    "keyboard_only",
]
HotkeyModifier: TypeAlias = Literal["ctrl", "alt", "shift", "win"]


DEFAULT_CONFIG_PATH = Path("config/default.toml")
DEFAULT_SHOW_BADGE_BACKGROUND_PATH = Path("config/show-badge.png")
DEFAULT_SHOW_BADGE_HOTSPOT = (0, 0)
# Symmetric physical center distances preserve nearby labels consistently even
# when DPI or a font trial changes the rendered badge bounds.
DEFAULT_SHOW_BADGE_OVERLAP_THRESHOLD_X_PX = 21
DEFAULT_SHOW_BADGE_OVERLAP_THRESHOLD_Y_PX = 21
DEFAULT_INSERTION_POLICY_PATH = Path(
    "config/insertion/context-rules.yaml"
)
DEFAULT_TRANSCRIPTION_GUIDELINES_PATH = Path(
    "config/transcription/base.en-US.yaml"
)
# Mirrors DEFAULT_REPLACEMENTS_DIR and DEFAULT_SPOKEN_PUNCTUATION_DIR of the
# transcription package, which is imported lazily here, so the literals are
# repeated the same way the guideline and casing paths above are.
DEFAULT_REPLACEMENTS_DIR = Path("config/transcription/replacements")
DEFAULT_PUNCTUATION_DIR = Path("config/transcription/punctuation")
# Mirrors applications.catalog.DEFAULT_APPLICATIONS_DIR, imported lazily too.
DEFAULT_APPLICATIONS_DIR = Path("config/applications")
DEFAULT_CASING_LEXICON_PATH = Path("config/recognition/casing.en-US.yaml")
# CTranslate2 half-precision modes exist only on CUDA; CPU builds reject them
# at load time, so validation refuses them up front for device = "cpu".
WHISPER_CUDA_ONLY_COMPUTE_TYPES = frozenset({"float16", "int8_float16"})
WHISPER_COMPUTE_TYPES = frozenset(
    {"int8", "int8_float32", "float32"} | WHISPER_CUDA_ONLY_COMPUTE_TYPES
)
_CONFIG_ROOT_SECTIONS = frozenset(
    {
        "acceleration",
        "audio",
        "endpointing",
        "debug",
        "explanation",
        "models",
        "whisper",
        "commands",
        "hotkeys",
        "overlay_font",
        "show",
        "grid",
        "directives",
        "insertion",
        "transcription",
        "context",
        "context_status",
        "actions",
        "phonetics",
        "recognition",
        "lexicon",
        "applications",
    }
)
_LEGACY_CONFIG_KEYS = frozenset({"voice_mode"})
_KNOWN_MODIFIER_NAMES = frozenset({"shift", "ctrl", "alt", "win"})
_HOTKEY_MODIFIER_ORDER = ("ctrl", "alt", "shift", "win")
PROGRAM_MAX_STEPS_LIMIT = 8
PROGRAM_MAX_SEGMENTATIONS_LIMIT = 64
QUALITY_PAYLOAD_LEAD_IN_MS_LIMIT = 150
QUALITY_PAYLOAD_REPLAY_CHUNK_MS_LIMIT = 1_000
QUALITY_FRAME_QUEUE_CAPACITY_LIMIT = 4_096
TRANSCRIPTION_MAX_RENDER_CHARS_LIMIT = 1_000_000
TEXT_EFFECT_TIMEOUT_MS_LIMIT = 60_000
MAX_LIVE_TEXT_UTF16_UNITS_LIMIT = 65_536
TEXT_CANCEL_CHUNK_UTF16_UNITS_LIMIT = 4_096
SHOW_MAX_TARGETS_LIMIT = 999
# Reviewed ceilings for the lexicon settings. They bound per-utterance
# matching, overlay, and learned-store work; the authored values inside
# them stay preferences.
LEXICON_MAX_SPAN_TOKENS_LIMIT = 16
LEXICON_MAX_CHOICES_LIMIT = 99
LEXICON_MAX_LEARNED_ENTRIES_LIMIT = 1_048_576
LEXICON_MAX_CONTEXT_WORDS_LIMIT = 4_096
DEFAULT_CHOOSER_FONT_SCALE_MULTIPLIERS: FontScaleMultipliers = (
    (100, 1),
    (150, 1.5),
    (200, 2),
    (250, 2.5),
    (300, 3),
    (400, 4),
)


def _load_default_application_catalog_config() -> BuiltinApplicationCatalog:
    from voice_muffin.applications.catalog import load_default_application_catalog

    return load_default_application_catalog()


def _load_default_insertion_policy_config() -> InsertionPolicyConfiguration:
    from voice_muffin.insertion.policy import load_default_insertion_policy

    return load_default_insertion_policy()


def _load_default_casing_lexicon_config() -> CasingLexicon:
    from voice_muffin.recognition.casing import load_default_casing_lexicon

    return load_default_casing_lexicon()


def _load_default_word_frequencies_config() -> WordFrequencies:
    from voice_muffin.lexicon.word_frequencies import load_default_word_frequencies

    # The locale DirectivesConfig defaults to; a loaded configuration passes
    # its own locale's list explicitly.
    return load_default_word_frequencies("en-US")


def _load_default_stopwords_config() -> WordList:
    from voice_muffin.lexicon.common_words import load_default_stopwords

    return load_default_stopwords()


def _load_default_transcription_guideline_config(
) -> TranscriptionGuidelineConfiguration:
    from voice_muffin.transcription.guidelines import (
        load_default_transcription_guidelines,
    )

    return load_default_transcription_guidelines()


def _load_default_spoken_punctuation_config() -> SpokenPunctuationCatalog:
    from voice_muffin.transcription.punctuation import (
        load_default_spoken_punctuation_catalog,
    )

    return load_default_spoken_punctuation_catalog()


def _load_default_number_catalog_config() -> NumberCatalog:
    from voice_muffin.number_parsing import load_default_number_catalog

    return load_default_number_catalog()


def _load_default_homophone_catalog_config() -> HomophoneCatalog:
    from voice_muffin.transcription.homophones import load_default_homophone_catalog

    # As with the word frequencies: the default locale's catalog here, the
    # configured locale's catalog from a loaded configuration.
    return load_default_homophone_catalog("en-US")


def _load_default_phone_distances_config() -> PhoneDistances | None:
    from voice_muffin.phonetics.sound_distance import load_default_phone_distances

    # As with the homophone catalog: the default locale's table here, the
    # configured locale's from a loaded configuration.
    return load_default_phone_distances("en-US")


def _load_default_sound_alikes_config() -> SoundAlikes | None:
    from voice_muffin.lexicon.sound_alikes import load_default_sound_alikes

    # The header only; the body is parsed on first use (M200).
    return load_default_sound_alikes("en-US")


def _load_default_replacement_catalog_config() -> ReplacementCatalog:
    from voice_muffin.transcription.replacements import (
        load_default_replacement_catalog,
    )

    return load_default_replacement_catalog()


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    sample_width_bytes: int = 2
    sample_format: str = "pcm_s16le"
    block_ms: int = 20
    queue_max_chunks: int = 500

    def __post_init__(self) -> None:
        for name in (
            "sample_rate",
            "channels",
            "sample_width_bytes",
            "block_ms",
            "queue_max_chunks",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"audio.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"audio.{name} must be positive")
        if self.channels > 32:
            raise ValueError("audio.channels exceeds the reviewed maximum of 32")
        if self.sample_width_bytes not in {1, 2, 3, 4}:
            raise ValueError("audio.sample_width_bytes must be one of: 1, 2, 3, 4")
        if not isinstance(self.sample_format, str):
            raise TypeError("audio.sample_format must be a string")
        if self.sample_format != "pcm_s16le":
            raise ValueError("audio.sample_format must be pcm_s16le")
        if self.sample_width_bytes != 2:
            raise ValueError("pcm_s16le requires audio.sample_width_bytes=2")

    def to_audio_format(self) -> AudioFormat:
        return AudioFormat(
            sample_rate=self.sample_rate,
            channels=self.channels,
            sample_width_bytes=self.sample_width_bytes,
            sample_format=self.sample_format,
        )


@dataclass(frozen=True)
class EndpointingConfig:
    vad_aggressiveness: int = 2
    pre_roll_ms: int = 400
    min_speech_ms: int = 160
    end_silence_ms: int = 600
    max_utterance_ms: int = 30000

    def __post_init__(self) -> None:
        for name in (
            "vad_aggressiveness",
            "pre_roll_ms",
            "min_speech_ms",
            "end_silence_ms",
            "max_utterance_ms",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"endpointing.{name} must be an integer")
        if self.vad_aggressiveness not in {0, 1, 2, 3}:
            raise ValueError("endpointing.vad_aggressiveness must be between 0 and 3")
        if self.pre_roll_ms < 0:
            raise ValueError("endpointing.pre_roll_ms must be non-negative")
        for name in ("min_speech_ms", "end_silence_ms", "max_utterance_ms"):
            if getattr(self, name) <= 0:
                raise ValueError(f"endpointing.{name} must be positive")
        if self.min_speech_ms > self.max_utterance_ms:
            raise ValueError(
                "endpointing.min_speech_ms must not exceed max_utterance_ms"
            )


@dataclass(frozen=True)
class SensitiveDebugPolicy:
    """Independent local grants for transcript and raw-audio diagnostics."""

    allow_sensitive_transcript_text: bool = False
    allow_sensitive_audio_persistence: bool = False

    def __post_init__(self) -> None:
        for name in (
            "allow_sensitive_transcript_text",
            "allow_sensitive_audio_persistence",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"debug.{name} must be a boolean")


@dataclass(frozen=True)
class DebugConfig:
    base_dir: str = "debug_runs"
    save_stream_wav: bool = False
    save_utterance_wavs: bool = False
    save_event_log: bool = False
    allow_sensitive_transcript_text: bool = True
    allow_sensitive_audio_persistence: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.base_dir, str) or not self.base_dir.strip():
            raise ValueError("debug.base_dir must not be empty")
        object.__setattr__(self, "base_dir", self.base_dir.strip())
        for name in (
            "save_stream_wav",
            "save_utterance_wavs",
            "save_event_log",
            "allow_sensitive_transcript_text",
            "allow_sensitive_audio_persistence",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"debug.{name} must be a boolean")
        if (
            self.save_stream_wav or self.save_utterance_wavs
        ) and not self.allow_sensitive_audio_persistence:
            raise ValueError(
                "debug audio saving requires "
                "allow_sensitive_audio_persistence=true"
            )

    @property
    def sensitive_policy(self) -> SensitiveDebugPolicy:
        return SensitiveDebugPolicy(
            allow_sensitive_transcript_text=self.allow_sensitive_transcript_text,
            allow_sensitive_audio_persistence=(
                self.allow_sensitive_audio_persistence
            ),
        )


@dataclass(frozen=True)
class ExplanationConfig:
    """Bounded process-lifetime storage for per-utterance explanations."""

    retention_count: int = 50
    entry_cap: int = 256
    pending_event_queue_bound: int = 1024

    def __post_init__(self) -> None:
        for name in (
            "retention_count",
            "entry_cap",
            "pending_event_queue_bound",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"explanation.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"explanation.{name} must be positive")


@dataclass(frozen=True)
class ModelsConfig:
    quality_model: QualityModelId = "whisper-base"
    vosk_small_path: str = "models/vosk/vosk-model-small-en-us-0.15"
    vosk_big_path: str = "models/vosk/vosk-model-en-us-0.22"
    whisper_base_path: str = "models/whisper/base.en"
    whisper_small_path: str = "models/whisper/small.en"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "quality_model",
            normalize_quality_model_id(self.quality_model),
        )
        for name in (
            "vosk_small_path",
            "vosk_big_path",
            "whisper_base_path",
            "whisper_small_path",
        ):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"models.{name} must be a string")
            if not value.strip():
                raise ValueError(f"models.{name} must not be empty")
            object.__setattr__(self, name, value.strip())

    @property
    def selected_definition(self) -> QualityModelDefinition:
        return quality_model_definition(self.quality_model)

    @property
    def selected_path(self) -> str:
        return self.path_for(self.quality_model)

    def path_for(self, model_id: QualityModelId) -> str:
        definition = quality_model_definition(model_id)
        value = getattr(self, definition.path_field)
        assert isinstance(value, str)
        return value

    def availability(
        self, roots: ModelSearchRoots | None = None
    ) -> tuple[QualityModelAvailability, ...]:
        """Catalog order; `roots` None keeps the launch working directory rule."""

        return tuple(
            inspect_quality_model(definition, self.path_for(definition.model_id), roots)
            for definition in QUALITY_MODELS
        )


@dataclass(frozen=True)
class WhisperConfig:
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads_quality: int = 0
    beam_size: int = 5
    quality_initial_prompt: str = ""

    def __post_init__(self) -> None:
        for name in ("device", "compute_type", "quality_initial_prompt"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"whisper.{name} must be a string")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("whisper.device must be one of: cpu, cuda")
        if self.compute_type not in WHISPER_COMPUTE_TYPES:
            accepted = ", ".join(sorted(WHISPER_COMPUTE_TYPES))
            raise ValueError(f"whisper.compute_type must be one of: {accepted}")
        if self.device == "cpu" and self.compute_type in WHISPER_CUDA_ONLY_COMPUTE_TYPES:
            raise ValueError(
                f"whisper.compute_type {self.compute_type!r} requires whisper.device = \"cuda\""
            )
        if (
            not isinstance(self.cpu_threads_quality, int)
            or isinstance(self.cpu_threads_quality, bool)
        ):
            raise TypeError("whisper.cpu_threads_quality must be an integer")
        if self.cpu_threads_quality < 0:
            raise ValueError("whisper.cpu_threads_quality must be non-negative")
        if not isinstance(self.beam_size, int) or isinstance(self.beam_size, bool):
            raise TypeError("whisper.beam_size must be an integer")
        if self.beam_size <= 0:
            raise ValueError("whisper.beam_size must be positive")


@dataclass(frozen=True)
class CommandsConfig:
    packs_dir: str = "config/commands"
    auto_release_modifiers: tuple[str, ...] = ("shift", "ctrl")
    overlay_navigation_enabled: bool = True
    # Folder of the user's commands.json; empty selects the per-user folder.
    # Unlike the other user stores, its contents are part of the configuration
    # generation: they decide which commands exist.
    data_dir: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.overlay_navigation_enabled, bool):
            raise TypeError("commands.overlay_navigation_enabled must be a boolean")
        if not isinstance(self.packs_dir, str) or not self.packs_dir.strip():
            raise ValueError("commands.packs_dir must not be empty")
        object.__setattr__(self, "packs_dir", self.packs_dir.strip())
        if not isinstance(self.data_dir, str):
            raise TypeError("commands.data_dir must be a string")
        object.__setattr__(self, "data_dir", self.data_dir.strip())
        if not isinstance(self.auto_release_modifiers, tuple) or not all(
            isinstance(modifier, str) for modifier in self.auto_release_modifiers
        ):
            raise TypeError(
                "commands.auto_release_modifiers must be an immutable string tuple"
            )
        unknown = sorted(set(self.auto_release_modifiers) - _KNOWN_MODIFIER_NAMES)
        if unknown:
            known = ", ".join(sorted(_KNOWN_MODIFIER_NAMES))
            raise ValueError(
                "commands.auto_release_modifiers contains unknown modifier "
                f"name(s): {', '.join(unknown)}; expected only: {known}"
            )
        if len(self.auto_release_modifiers) != len(
            set(self.auto_release_modifiers)
        ):
            raise ValueError(
                "commands.auto_release_modifiers must not contain duplicates"
            )


class HotkeyBindingError(ValueError):
    """A configuration binding could not be parsed into one global hotkey."""

    def __init__(
        self,
        binding: str,
        token: str | None,
        detail: str,
    ) -> None:
        self.binding = binding
        self.token = token
        rendered_token = "<missing>" if token is None else token
        super().__init__(
            "hotkeys.mic_toggle token "
            f"{rendered_token!r} in {binding!r}: {detail}"
        )


@dataclass(frozen=True)
class HotkeyBinding:
    modifiers: frozenset[HotkeyModifier]
    key: str

    def __post_init__(self) -> None:
        if not isinstance(self.modifiers, frozenset):
            raise TypeError("hotkey modifiers must be a frozenset")
        if not self.modifiers:
            raise ValueError("a hotkey binding requires at least one modifier")
        unknown = sorted(set(self.modifiers) - set(_HOTKEY_MODIFIER_ORDER))
        if unknown:
            raise ValueError(
                "unsupported hotkey modifier(s): " + ", ".join(unknown)
            )
        if not isinstance(self.key, str):
            raise TypeError("hotkey key must be a string")
        normalized_key = self.key.strip().casefold()
        if not _is_hotkey_key(normalized_key):
            raise ValueError(f"unsupported hotkey key: {self.key!r}")
        object.__setattr__(self, "key", normalized_key)

    def __str__(self) -> str:
        ordered = (
            modifier
            for modifier in _HOTKEY_MODIFIER_ORDER
            if modifier in self.modifiers
        )
        return "+".join((*ordered, self.key))


def parse_hotkey_binding(value: str | None) -> HotkeyBinding | None:
    """Parse ``ctrl+alt+m`` form; an empty value disables the binding."""

    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("hotkeys.mic_toggle must be a string or None")
    binding = value.strip()
    if not binding:
        return None

    modifiers: set[HotkeyModifier] = set()
    key: str | None = None
    for raw_token in binding.split("+"):
        token = raw_token.strip().casefold()
        if not token:
            raise HotkeyBindingError(binding, raw_token, "empty token")
        if token in _HOTKEY_MODIFIER_ORDER:
            modifier = cast(HotkeyModifier, token)
            if modifier in modifiers:
                raise HotkeyBindingError(
                    binding,
                    raw_token.strip(),
                    "duplicate modifier",
                )
            modifiers.add(modifier)
            continue
        if not _is_hotkey_key(token):
            raise HotkeyBindingError(
                binding,
                raw_token.strip(),
                "expected a letter, digit, or f1-f24",
            )
        if key is not None:
            raise HotkeyBindingError(
                binding,
                raw_token.strip(),
                f"second key token after {key!r}",
            )
        key = token

    if key is None:
        raise HotkeyBindingError(binding, None, "one key token is required")
    if not modifiers:
        raise HotkeyBindingError(
            binding,
            key,
            "at least one modifier is required",
        )
    return HotkeyBinding(frozenset(modifiers), key)


def _is_hotkey_key(token: str) -> bool:
    if len(token) == 1 and ("a" <= token <= "z" or "0" <= token <= "9"):
        return True
    suffix = token[1:]
    if (
        not token.startswith("f")
        or not suffix
        or any(character < "0" or character > "9" for character in suffix)
    ):
        return False
    function_number = int(suffix)
    return suffix == str(function_number) and 1 <= function_number <= 24


def _default_mic_toggle_binding() -> HotkeyBinding:
    binding = parse_hotkey_binding("ctrl+alt+m")
    assert binding is not None
    return binding


@dataclass(frozen=True)
class HotkeysConfig:
    mic_toggle: HotkeyBinding | None = field(
        default_factory=_default_mic_toggle_binding
    )

    def __post_init__(self) -> None:
        if self.mic_toggle is not None and not isinstance(
            self.mic_toggle,
            HotkeyBinding,
        ):
            raise TypeError(
                "hotkeys.mic_toggle must be a parsed HotkeyBinding or None"
            )


@dataclass(frozen=True)
class OverlayFontConfig:
    """Independent display-scale thresholds for Grid and Show fonts."""

    grid_scale_multipliers: FontScaleMultipliers = DEFAULT_FONT_SCALE_MULTIPLIERS
    show_scale_multipliers: FontScaleMultipliers = DEFAULT_FONT_SCALE_MULTIPLIERS

    def __post_init__(self) -> None:
        for name in ("grid_scale_multipliers", "show_scale_multipliers"):
            object.__setattr__(
                self,
                name,
                normalize_font_scale_multipliers(
                    getattr(self, name),
                    field=f"overlay_font.{name}",
                ),
            )


@dataclass(frozen=True)
class ShowConfig:
    """Bounded, platform-neutral configuration for numbered Show targets."""

    enabled: bool = True
    max_targets: int = 999
    capture_timeout_ms: int = 5000
    background_discovery_grace_ms: int = 1000
    bulk_fetch_timeout_ms: int = 3000
    min_target_px: int = 6
    verify_targets: bool = False
    sticky_refresh_delay_ms: int = 250
    font_size_px: int = GRID_FONT_SIZE_PX
    badge_background_path: str = str(DEFAULT_SHOW_BADGE_BACKGROUND_PATH)
    label_style: str = "default"
    badge_hotspot: tuple[int, int] = DEFAULT_SHOW_BADGE_HOTSPOT
    badge_overlap_threshold_x_px: int = DEFAULT_SHOW_BADGE_OVERLAP_THRESHOLD_X_PX
    badge_overlap_threshold_y_px: int = DEFAULT_SHOW_BADGE_OVERLAP_THRESHOLD_Y_PX

    def __post_init__(self) -> None:
        validate_label_style(self.label_style, "show")
        if not isinstance(self.enabled, bool):
            raise TypeError("show.enabled must be a boolean")
        if not isinstance(self.verify_targets, bool):
            raise TypeError("show.verify_targets must be a boolean")
        if (
            not isinstance(self.badge_background_path, str)
            or not self.badge_background_path.strip()
        ):
            raise ValueError("show.badge_background_path must not be empty")
        object.__setattr__(
            self,
            "badge_background_path",
            Path(self.badge_background_path.strip()).as_posix(),
        )
        raw_hotspot = self.badge_hotspot
        if not isinstance(raw_hotspot, (list, tuple)) or len(raw_hotspot) != 2:
            raise TypeError("show.badge_hotspot must be an x/y coordinate")
        hotspot = tuple(raw_hotspot)
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in hotspot
        ):
            raise TypeError("show.badge_hotspot coordinates must be integers")
        if any(value < 0 for value in hotspot):
            raise ValueError("show.badge_hotspot coordinates must be non-negative")
        object.__setattr__(self, "badge_hotspot", hotspot)
        for name in (
            "max_targets",
            "capture_timeout_ms",
            "background_discovery_grace_ms",
            "bulk_fetch_timeout_ms",
            "min_target_px",
            "sticky_refresh_delay_ms",
            "font_size_px",
            "badge_overlap_threshold_x_px",
            "badge_overlap_threshold_y_px",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"show.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"show.{name} must be positive")
        if self.max_targets > SHOW_MAX_TARGETS_LIMIT:
            raise ValueError(
                "show.max_targets exceeds the reviewed maximum of "
                f"{SHOW_MAX_TARGETS_LIMIT}"
            )


@dataclass(frozen=True)
class GridConfig:
    """Cell geometry and label styling for the three-symbol grid."""

    enabled: bool = True
    cell_size_dip: int = 32
    font_size_px: int = GRID_FONT_SIZE_PX
    label_text_color: int = GRID_LABEL_TEXT_COLOR
    label_background_color: int = GRID_LABEL_BACKGROUND_COLOR
    label_background_alpha: int = GRID_LABEL_BACKGROUND_ALPHA
    label_style: str = "default"

    def __post_init__(self) -> None:
        validate_label_style(self.label_style, "grid")
        if not isinstance(self.enabled, bool):
            raise TypeError("grid.enabled must be a boolean")
        if type(self.cell_size_dip) is not int or self.cell_size_dip <= 0:
            raise ValueError("grid.cell_size_dip must be a positive integer")
        if type(self.font_size_px) is not int or self.font_size_px <= 0:
            raise ValueError("grid.font_size_px must be a positive integer")
        if (
            type(self.label_text_color) is not int
            or not 0 <= self.label_text_color <= 0xFFFFFF
        ):
            raise ValueError(
                "grid.label_text_color must be a 24-bit RGB integer"
            )
        # Keep the authored color independent from alpha so transparency changes
        # do not require premultiplying or rewriting the RGB value.
        if (
            type(self.label_background_color) is not int
            or not 0 <= self.label_background_color <= 0xFFFFFF
        ):
            raise ValueError(
                "grid.label_background_color must be a 24-bit RGB integer"
            )
        if (
            type(self.label_background_alpha) is not int
            or not 0 <= self.label_background_alpha <= 255
        ):
            raise ValueError(
                "grid.label_background_alpha must be an integer between 0 and 255"
            )


@dataclass(frozen=True)
class DirectivesConfig:
    catalog_path: str = str(DEFAULT_DIRECTIVE_CATALOG_PATH)
    locale: str = "en-US"

    def __post_init__(self) -> None:
        if not isinstance(self.catalog_path, str) or not self.catalog_path.strip():
            raise ValueError("directives.catalog_path must not be empty")
        if not isinstance(self.locale, str) or not self.locale.strip():
            raise ValueError("directives.locale must not be empty")
        object.__setattr__(self, "catalog_path", self.catalog_path.strip())
        object.__setattr__(self, "locale", self.locale.strip())


@dataclass(frozen=True)
class InsertionConfig:
    context_rules_path: str = str(DEFAULT_INSERTION_POLICY_PATH)
    allow_unknown_editability: bool = True
    dictation_context_fallback: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.context_rules_path, str)
            or not self.context_rules_path.strip()
        ):
            raise ValueError(
                "insertion.context_rules_path must not be empty"
            )
        object.__setattr__(
            self,
            "context_rules_path",
            self.context_rules_path.strip(),
        )
        if type(self.allow_unknown_editability) is not bool:
            raise TypeError(
                "insertion.allow_unknown_editability must be a boolean"
            )
        if type(self.dictation_context_fallback) is not bool:
            raise TypeError(
                "insertion.dictation_context_fallback must be a boolean"
            )


@dataclass(frozen=True)
class TranscriptionConfig:
    guidelines_path: str = str(
        DEFAULT_TRANSCRIPTION_GUIDELINES_PATH
    )
    # POSIX form, so an omitted [transcription] section produces the same
    # value as the shipped TOML and the same configuration generation on
    # every platform.
    replacements_dir: str = DEFAULT_REPLACEMENTS_DIR.as_posix()
    punctuation_dir: str = DEFAULT_PUNCTUATION_DIR.as_posix()
    # Empty selects the per-user folder; the document is punctuation.json in it.
    punctuation_user_dir: str = ""
    max_render_chars: int = 16_384

    def __post_init__(self) -> None:
        if (
            not isinstance(self.guidelines_path, str)
            or not self.guidelines_path.strip()
        ):
            raise ValueError(
                "transcription.guidelines_path must not be empty"
            )
        object.__setattr__(
            self,
            "guidelines_path",
            self.guidelines_path.strip(),
        )
        for name in ("replacements_dir", "punctuation_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"transcription.{name} must not be empty")
            object.__setattr__(self, name, value.strip())
        if not isinstance(self.punctuation_user_dir, str):
            raise TypeError("transcription.punctuation_user_dir must be a string")
        object.__setattr__(
            self, "punctuation_user_dir", self.punctuation_user_dir.strip()
        )
        if (
            not isinstance(self.max_render_chars, int)
            or isinstance(self.max_render_chars, bool)
        ):
            raise TypeError(
                "transcription.max_render_chars must be an integer"
            )
        if self.max_render_chars <= 0:
            raise ValueError(
                "transcription.max_render_chars must be positive"
            )
        if (
            self.max_render_chars
            > TRANSCRIPTION_MAX_RENDER_CHARS_LIMIT
        ):
            raise ValueError(
                "transcription.max_render_chars exceeds the reviewed "
                f"maximum of {TRANSCRIPTION_MAX_RENDER_CHARS_LIMIT}"
            )


@dataclass(frozen=True)
class LexiconScoringConfig:
    """Authored score weights, tuned against the M127 benchmark corpus."""

    minimum_similarity: float = 0.80
    apply_threshold: float = 0.85
    offer_threshold: float = 0.35
    similarity_weight: float = 4.0
    common_word_penalty: float = 3.0
    # A word is common, and so guarded by the penalty, when the locale's
    # frequency list counts it at least this often.
    common_word_min_count: int = 1273
    # The w in a catalog pair's w * ln(count(target) / count(heard)); zero
    # scores every reviewed pair alike.
    catalog_frequency_weight: float = 0.25
    min_fuzzy_phones: int = 4
    context_clip: float = 3.0
    context_smoothing: float = 0.5
    context_min_support: int = 2
    context_weight_near: float = 1.0
    context_weight_sentence: float = 0.5
    context_weight_far: float = 0.25
    near_window_tokens: int = 3
    far_window_tokens: int = 40
    # Words one context bucket counts, strongest first, for and against apiece:
    # the words of one document co-occur together and are not independent votes.
    context_top_words: int = 3
    # The k in prior = ln((selected + k) / (rejected + k)): larger values need
    # more choices before history moves a score.
    prior_smoothing: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "minimum_similarity",
            "apply_threshold",
            "offer_threshold",
            "similarity_weight",
            "common_word_penalty",
            "catalog_frequency_weight",
            "context_clip",
            "context_smoothing",
            "prior_smoothing",
            "context_weight_near",
            "context_weight_sentence",
            "context_weight_far",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"lexicon.scoring.{name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"lexicon.scoring.{name} must be finite")
            object.__setattr__(self, name, float(value))
        # The similarity term rescales [minimum_similarity, 1] onto [-1, 1], so
        # a minimum of one divides by zero and a minimum of zero would score
        # entirely unrelated phone sequences.
        if not 0 < self.minimum_similarity < 1:
            raise ValueError(
                "lexicon.scoring.minimum_similarity must be between zero and one"
            )
        for name in ("apply_threshold", "offer_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(
                    f"lexicon.scoring.{name} must be between zero and one"
                )
        if self.offer_threshold > self.apply_threshold:
            raise ValueError(
                "lexicon.scoring.offer_threshold must not exceed apply_threshold"
            )
        for name in (
            "similarity_weight",
            "common_word_penalty",
            "catalog_frequency_weight",
            "context_clip",
            "context_weight_near",
            "context_weight_sentence",
            "context_weight_far",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"lexicon.scoring.{name} must be non-negative")
        # Smoothing is the k of a log-likelihood ratio, undefined at zero for a
        # word never seen in one of the two event classes.
        if self.context_smoothing <= 0:
            raise ValueError("lexicon.scoring.context_smoothing must be positive")
        # Zero would take the log of zero for an entry never rejected or never chosen.
        if self.prior_smoothing <= 0:
            raise ValueError("lexicon.scoring.prior_smoothing must be positive")
        for name in (
            "common_word_min_count",
            "min_fuzzy_phones",
            "context_min_support",
            "near_window_tokens",
            "far_window_tokens",
            "context_top_words",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"lexicon.scoring.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"lexicon.scoring.{name} must be positive")
        # near is a window inside the utterance and far reaches past it, so the
        # buckets would overlap if far were the narrower of the two.
        if self.far_window_tokens < self.near_window_tokens:
            raise ValueError(
                "lexicon.scoring.far_window_tokens must not be smaller than "
                "lexicon.scoring.near_window_tokens"
            )


@dataclass(frozen=True)
class LexiconLearningConfig:
    """What a correction may persist, and how much of it is kept."""

    enabled: bool = True
    context_words: bool = True
    debug_log: bool = True
    auto_apply_min_selected: int = 2
    max_entries: int = 8192
    max_context_words_per_bucket: int = 64
    # A learned homophone also needs one counted supporting context word seen
    # in at least this many selections before it may apply automatically.
    homophone_min_context_events: int = 3

    def __post_init__(self) -> None:
        for name in ("enabled", "context_words", "debug_log"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"lexicon.learning.{name} must be a boolean")
        for name in (
            "auto_apply_min_selected",
            "max_entries",
            "max_context_words_per_bucket",
            "homophone_min_context_events",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"lexicon.learning.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"lexicon.learning.{name} must be positive")
        if self.max_entries > LEXICON_MAX_LEARNED_ENTRIES_LIMIT:
            raise ValueError(
                "lexicon.learning.max_entries exceeds the reviewed maximum of "
                f"{LEXICON_MAX_LEARNED_ENTRIES_LIMIT}"
            )
        if self.max_context_words_per_bucket > LEXICON_MAX_CONTEXT_WORDS_LIMIT:
            raise ValueError(
                "lexicon.learning.max_context_words_per_bucket exceeds the reviewed "
                f"maximum of {LEXICON_MAX_CONTEXT_WORDS_LIMIT}"
            )


@dataclass(frozen=True)
class LexiconChooserConfig:
    """The numbered correction overlay shown near the caret."""

    max_choices: int = 9
    timeout_s: float = 20
    font_size_px: int = 16
    font_scale_multipliers: FontScaleMultipliers = (
        DEFAULT_CHOOSER_FONT_SCALE_MULTIPLIERS
    )
    # Seconds the "No correction alternatives found" notice stays up; 0 disables it.
    no_candidates_notice_s: float = 1.5
    # Lowest score a vocabulary or learned match needs to be listed; dictation
    # keeps `scoring.offer_threshold` for what it retains, and the lower of the
    # two applies, so the chooser never hides a retained match.
    min_match_score: float = 0.05
    # Lowest score a catalog homophone or spelling-variant pair needs to be
    # listed. Alone, never combined with `scoring.offer_threshold`: catalog
    # pairs are not matcher candidates and never had an offer bar.
    min_catalog_score: float = 0.05
    # List the shipped homophone catalog's pairs after every other row; false
    # sorts all rows by score alone, where a likely pair can outrank the
    # user's own vocabulary.
    catalog_last: bool = True
    # One view of the whole text with labelled alternatives stacked over each
    # contested word (M132D); false keeps the numbered one-choice list.
    column_view: bool = True
    # Alternatives listed above one contested word in the column view.
    column_max_choices: int = 3

    def __post_init__(self) -> None:
        for name in ("catalog_last", "column_view"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"lexicon.chooser.{name} must be a boolean")
        for name in ("min_match_score", "min_catalog_score"):
            score = getattr(self, name)
            if isinstance(score, bool) or not isinstance(score, int | float):
                raise TypeError(f"lexicon.chooser.{name} must be a number")
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"lexicon.chooser.{name} must be within 0..1")
            object.__setattr__(self, name, float(score))
        for name in ("max_choices", "font_size_px", "column_max_choices"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"lexicon.chooser.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"lexicon.chooser.{name} must be positive")
        if self.max_choices > LEXICON_MAX_CHOICES_LIMIT:
            raise ValueError(
                "lexicon.chooser.max_choices exceeds the reviewed maximum of "
                f"{LEXICON_MAX_CHOICES_LIMIT}"
            )
        # Each column-view alternative carries one Grid symbol, and labels
        # never repeat in a session, so the alphabet bounds the list (C91).
        if self.column_view and self.max_choices > len(GRID_ALPHABET):
            raise ValueError(
                "lexicon.chooser.max_choices must be at most "
                f"{len(GRID_ALPHABET)} while column_view is true: the column "
                f"view labels alternatives with the Grid alphabet {GRID_ALPHABET}"
            )
        if isinstance(self.timeout_s, bool) or not isinstance(
            self.timeout_s, int | float
        ):
            raise TypeError("lexicon.chooser.timeout_s must be a number")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("lexicon.chooser.timeout_s must be positive")
        object.__setattr__(self, "timeout_s", float(self.timeout_s))
        notice = self.no_candidates_notice_s
        if isinstance(notice, bool) or not isinstance(notice, int | float):
            raise TypeError("lexicon.chooser.no_candidates_notice_s must be a number")
        if not math.isfinite(notice) or notice < 0:
            raise ValueError("lexicon.chooser.no_candidates_notice_s must not be negative")
        object.__setattr__(self, "no_candidates_notice_s", float(notice))
        object.__setattr__(
            self,
            "font_scale_multipliers",
            normalize_font_scale_multipliers(
                self.font_scale_multipliers,
                field="lexicon.chooser.font_scale_multipliers",
            ),
        )


@dataclass(frozen=True)
class LexiconSoundAlikesConfig:
    """Sound-alike corrections (M200): shipped close-sounding words and close vocabulary.

    Offer-only sources of `correct that`; dictation never reads them. Every
    value is an authored preference tuned on the benchmark corpus.
    """

    enabled: bool = True
    # A target of at most this many lexical words is narrow and gets a deep column.
    narrow_max_words: int = 2
    narrow_column_max_choices: int = 8
    # Wider targets list this many shipped sound-alikes in all, the best by
    # score wherever they fall, each scoring at least `wide_min_score`.
    wide_max_rows: int = 6
    wide_min_score: float = 0.50
    # Lowest score any shipped sound-alike needs to be listed.
    min_score: float = 0.05
    weight: float = 3.0
    frequency_weight: float = 0.25
    # The reduced learning rate: how strongly learned context moves a shipped
    # sound-alike's score, where a homophone's context counts 1.0.
    context_weight: float = 0.5
    vocabulary_min_similarity: float = 0.80

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("lexicon.sound_alikes.enabled must be a boolean")
        for name in (
            "wide_min_score", "min_score", "weight", "frequency_weight",
            "context_weight", "vocabulary_min_similarity",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"lexicon.sound_alikes.{name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"lexicon.sound_alikes.{name} must be finite")
            object.__setattr__(self, name, float(value))
        # The close-vocabulary sound term rescales [vocabulary_min_similarity, 1]
        # onto [-1, 1], so a floor of one divides by zero and zero admits anything.
        if not 0 < self.vocabulary_min_similarity < 1:
            raise ValueError(
                "lexicon.sound_alikes.vocabulary_min_similarity must be between zero and one"
            )
        for name in ("wide_min_score", "min_score", "context_weight"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"lexicon.sound_alikes.{name} must be within 0..1")
        for name in ("weight", "frequency_weight"):
            if getattr(self, name) < 0:
                raise ValueError(f"lexicon.sound_alikes.{name} must be non-negative")
        for name in ("narrow_max_words", "narrow_column_max_choices", "wide_max_rows"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"lexicon.sound_alikes.{name} must be an integer")
            # Zero wide rows is a valid choice: no shipped sound-alike for wide targets.
            if value < 0 or (value == 0 and name != "wide_max_rows"):
                raise ValueError(f"lexicon.sound_alikes.{name} must be positive")
        if self.narrow_column_max_choices > LEXICON_MAX_CHOICES_LIMIT:
            raise ValueError(
                "lexicon.sound_alikes.narrow_column_max_choices exceeds the reviewed "
                f"maximum of {LEXICON_MAX_CHOICES_LIMIT}"
            )


@dataclass(frozen=True)
class LexiconGateConfig:
    """The limits the M127 quality gate holds automatic replacement to.

    Read only by `devtools.benchmark_phonetics --gate`; runtime never consults
    them, which is why they stay out of `configuration_generation`.
    """

    max_false_change_rate: float = 0.005
    min_precision: float = 0.95
    min_recall: float = 0.50
    min_unchanged_sentences: int = 40
    min_mixed_sentences: int = 20

    def __post_init__(self) -> None:
        for name in ("max_false_change_rate", "min_precision", "min_recall"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"lexicon.gate.{name} must be a number")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"lexicon.gate.{name} must be between zero and one")
            object.__setattr__(self, name, float(value))
        for name in ("min_unchanged_sentences", "min_mixed_sentences"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"lexicon.gate.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"lexicon.gate.{name} must be positive")


@dataclass(frozen=True)
class ApplicationsConfig:
    """Where the built-in application entries come from and where the user's live.

    The user's entries, changes, and switch names are store contents, not
    settings: they never join configuration_generation.
    """

    # POSIX form, so an omitted section matches the shipped TOML on every platform.
    catalog_dir: str = DEFAULT_APPLICATIONS_DIR.as_posix()
    # Empty selects the per-user folder; the documents keep fixed names in it.
    data_dir: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.catalog_dir, str) or not self.catalog_dir.strip():
            raise ValueError("applications.catalog_dir must not be empty")
        object.__setattr__(self, "catalog_dir", self.catalog_dir.strip())
        if not isinstance(self.data_dir, str):
            raise TypeError("applications.data_dir must be a string")
        object.__setattr__(self, "data_dir", self.data_dir.strip())


@dataclass(frozen=True)
class LexiconConfig:
    """Settings for the per-user lexicon. The store contents are not settings.

    A store changes after every correction, so its contents are identified by a
    separate lexicon generation and never join configuration_generation; these
    authored settings do join it.
    """

    enabled: bool = True
    data_dir: str = ""
    proposal_deadline_ms: int = 50
    proposal_stall_ms: int = 2000
    correction_prepare_deadline_ms: int = 250
    auto_replace: bool = True
    max_span_tokens: int = 6
    scoring: LexiconScoringConfig = field(default_factory=LexiconScoringConfig)
    learning: LexiconLearningConfig = field(
        default_factory=LexiconLearningConfig
    )
    chooser: LexiconChooserConfig = field(default_factory=LexiconChooserConfig)
    sound_alikes: LexiconSoundAlikesConfig = field(
        default_factory=LexiconSoundAlikesConfig
    )
    gate: LexiconGateConfig = field(default_factory=LexiconGateConfig)

    def __post_init__(self) -> None:
        for name in ("enabled", "auto_replace"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"lexicon.{name} must be a boolean")
        if not isinstance(self.data_dir, str):
            raise TypeError("lexicon.data_dir must be a string")
        object.__setattr__(self, "data_dir", self.data_dir.strip())
        for name in (
            "proposal_deadline_ms",
            "proposal_stall_ms",
            "correction_prepare_deadline_ms",
            "max_span_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"lexicon.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"lexicon.{name} must be positive")
        # A stall is the longer bound: dictation abandons the proposal at the
        # deadline, and only a worker still running much later is stalled.
        if self.proposal_stall_ms <= self.proposal_deadline_ms:
            raise ValueError(
                "lexicon.proposal_stall_ms must be greater than "
                "lexicon.proposal_deadline_ms"
            )
        if self.max_span_tokens > LEXICON_MAX_SPAN_TOKENS_LIMIT:
            raise ValueError(
                "lexicon.max_span_tokens exceeds the reviewed maximum of "
                f"{LEXICON_MAX_SPAN_TOKENS_LIMIT}"
            )
        for name, expected in (
            ("scoring", LexiconScoringConfig),
            ("learning", LexiconLearningConfig),
            ("chooser", LexiconChooserConfig),
            ("sound_alikes", LexiconSoundAlikesConfig),
            ("gate", LexiconGateConfig),
        ):
            if not isinstance(getattr(self, name), expected):
                raise TypeError(f"lexicon.{name} must be a {expected.__name__}")


@dataclass(frozen=True)
class ContextConfig:
    enabled: bool = True
    speculative: bool = True
    capture_timeout_ms: int = 400
    max_capture_threads: int = 4
    max_prefetch_age_ms: int = 1500
    attach_window_precondition: bool = True
    selection_max_chars: int = 4096
    surrounding_before_chars: int = 2000
    surrounding_after_chars: int = 2000
    full_document_max_chars: int = 200000
    value_preview_max_chars: int = 256
    uia_call_timeout_ms: int = 150
    # One-shot in-capture reacquisition yield after a caret/boundary mismatch.
    # Keep 0 (immediate) until caret_retry measurements show immediate
    # reacquisition failing to repair.
    retry_yield_ms: int = 0
    recent_actions_history: int = 10


@dataclass(frozen=True)
class ContextStatusConfig:
    """Advisory context-status publication; never changes capture or execution."""

    enabled: bool = True
    stale_after_s: float = 30
    # M123 between-utterance sampler (on since 2026-09-16; the endpoint
    # capture is protected by the status admission rule, not by this flag).
    sampling: bool = True
    poll_interval_ms: int = 250
    settle_ms: int = 500
    heartbeat_s: float = 15
    # Same budget as the endpoint capture: the UIA rich capture reserves one
    # uia_call_timeout_ms of any deadline, so a short sampler deadline left
    # no time for the text group on ordinary applications (2026-09-16).
    capture_timeout_ms: int = 1200
    slow_window_ms: int = 600
    backoff_reset_s: float = 120

    def __post_init__(self) -> None:
        for name in ("enabled", "sampling"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"context_status.{name} must be a boolean")
        if not isinstance(self.stale_after_s, int | float) or isinstance(
            self.stale_after_s, bool
        ):
            raise TypeError("context_status.stale_after_s must be a number")
        if not math.isfinite(self.stale_after_s) or self.stale_after_s < 0:
            raise ValueError("context_status.stale_after_s must be non-negative")
        for name in ("poll_interval_ms", "settle_ms", "capture_timeout_ms", "slow_window_ms"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"context_status.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"context_status.{name} must be positive")
        for name in ("heartbeat_s", "backoff_reset_s"):
            value = getattr(self, name)
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise TypeError(f"context_status.{name} must be a number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"context_status.{name} must be positive")


@dataclass(frozen=True)
class ActionsConfig:
    semantic_timeout_ms: int = 3000
    activation_confirm_ms: int = 800
    program_step_delay_ms: int = 50
    target_context_chars: int = 32
    semantic_text_strategy: SemanticTextStrategy = "best_available"
    semantic_keyboard_max_steps: int = 512
    text_effect_timeout_ms: int = 3000
    max_live_text_utf16_units: int = 2048
    text_cancel_chunk_utf16_units: int = 64
    wheel_notch_interval_ms: int = 10

    def __post_init__(self) -> None:
        for name in (
            "semantic_timeout_ms",
            "activation_confirm_ms",
            "target_context_chars",
            "semantic_keyboard_max_steps",
            "text_effect_timeout_ms",
            "max_live_text_utf16_units",
            "text_cancel_chunk_utf16_units",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"actions.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"actions.{name} must be positive")
        if not isinstance(self.program_step_delay_ms, int) or isinstance(
            self.program_step_delay_ms,
            bool,
        ):
            raise TypeError("actions.program_step_delay_ms must be an integer")
        if self.program_step_delay_ms < 0:
            raise ValueError(
                "actions.program_step_delay_ms must be non-negative"
            )
        if not isinstance(self.wheel_notch_interval_ms, int) or isinstance(
            self.wheel_notch_interval_ms,
            bool,
        ):
            raise TypeError("actions.wheel_notch_interval_ms must be an integer")
        if self.wheel_notch_interval_ms < 0:
            raise ValueError("actions.wheel_notch_interval_ms must be non-negative")
        if not isinstance(self.semantic_text_strategy, str):
            raise TypeError("actions.semantic_text_strategy must be a string")
        if self.semantic_text_strategy not in {
            "best_available",
            "uia_only",
            "keyboard_only",
        }:
            raise ValueError(
                "actions.semantic_text_strategy must be one of: "
                "best_available, uia_only, keyboard_only"
            )
        if self.text_effect_timeout_ms > TEXT_EFFECT_TIMEOUT_MS_LIMIT:
            raise ValueError(
                "actions.text_effect_timeout_ms exceeds the reviewed maximum "
                f"of {TEXT_EFFECT_TIMEOUT_MS_LIMIT}"
            )
        if (
            self.max_live_text_utf16_units
            > MAX_LIVE_TEXT_UTF16_UNITS_LIMIT
        ):
            raise ValueError(
                "actions.max_live_text_utf16_units exceeds the reviewed "
                f"maximum of {MAX_LIVE_TEXT_UTF16_UNITS_LIMIT}"
            )
        if (
            self.text_cancel_chunk_utf16_units
            > TEXT_CANCEL_CHUNK_UTF16_UNITS_LIMIT
        ):
            raise ValueError(
                "actions.text_cancel_chunk_utf16_units exceeds the reviewed "
                f"maximum of {TEXT_CANCEL_CHUNK_UTF16_UNITS_LIMIT}"
            )
        if (
            self.text_cancel_chunk_utf16_units
            > self.max_live_text_utf16_units
        ):
            raise ValueError(
                "actions.text_cancel_chunk_utf16_units must not exceed "
                "actions.max_live_text_utf16_units"
            )


@dataclass(frozen=True)
class QualityRecognitionConfig:
    enabled: bool = True
    eager_local: bool = True
    eager_remote: bool = False
    remote_audio_consent: bool = False
    payload_lead_in_ms: int = 80
    payload_replay_chunk_ms: int = 100
    frame_queue_capacity: int = 64
    late_result_policy: QualityLateResultPolicy = "discard"

    def __post_init__(self) -> None:
        for name in (
            "enabled",
            "eager_local",
            "eager_remote",
            "remote_audio_consent",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"recognition.quality.{name} must be a boolean")
        for name in (
            "payload_lead_in_ms",
            "payload_replay_chunk_ms",
            "frame_queue_capacity",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"recognition.quality.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"recognition.quality.{name} must be positive")
        if self.payload_lead_in_ms > QUALITY_PAYLOAD_LEAD_IN_MS_LIMIT:
            raise ValueError(
                "recognition.quality.payload_lead_in_ms exceeds the reviewed "
                f"maximum of {QUALITY_PAYLOAD_LEAD_IN_MS_LIMIT}"
            )
        if self.payload_replay_chunk_ms > QUALITY_PAYLOAD_REPLAY_CHUNK_MS_LIMIT:
            raise ValueError(
                "recognition.quality.payload_replay_chunk_ms exceeds the reviewed "
                f"maximum of {QUALITY_PAYLOAD_REPLAY_CHUNK_MS_LIMIT}"
            )
        if self.frame_queue_capacity > QUALITY_FRAME_QUEUE_CAPACITY_LIMIT:
            raise ValueError(
                "recognition.quality.frame_queue_capacity exceeds the reviewed "
                f"maximum of {QUALITY_FRAME_QUEUE_CAPACITY_LIMIT}"
            )
        if self.late_result_policy != "discard":
            raise ValueError(
                "recognition.quality.late_result_policy must be discard in M13D4b"
            )


@dataclass(frozen=True)
class CasingRepairConfig:
    enabled: bool = True
    # POSIX form so a default-constructed config and the shipped TOML agree on
    # every platform; the configuration generation hashes this value.
    lexicon_path: str = DEFAULT_CASING_LEXICON_PATH.as_posix()

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("recognition.casing.enabled must be a boolean")
        if not isinstance(self.lexicon_path, str) or not self.lexicon_path.strip():
            raise ValueError("recognition.casing.lexicon_path must not be empty")
        object.__setattr__(self, "lexicon_path", self.lexicon_path.strip())


@dataclass(frozen=True)
class RecognitionConfig:
    stream_finalize_timeout_ms: int = 500
    bias_vocabulary: BiasVocabularyMode = "command_plus_context"
    catalog_bootstrap_timeout_ms: int = 100
    bias_context_max_dynamic_words: int = 512
    program_max_steps: int = PROGRAM_MAX_STEPS_LIMIT
    program_max_segmentations: int = PROGRAM_MAX_SEGMENTATIONS_LIMIT
    quality: QualityRecognitionConfig = field(
        default_factory=QualityRecognitionConfig
    )
    casing: CasingRepairConfig = field(default_factory=CasingRepairConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.quality, QualityRecognitionConfig):
            raise TypeError(
                "recognition.quality must be a QualityRecognitionConfig"
            )
        if not isinstance(self.casing, CasingRepairConfig):
            raise TypeError("recognition.casing must be a CasingRepairConfig")
        for name in (
            "stream_finalize_timeout_ms",
            "catalog_bootstrap_timeout_ms",
            "bias_context_max_dynamic_words",
            "program_max_steps",
            "program_max_segmentations",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"recognition.{name} must be an integer")
            if value <= 0:
                raise ValueError(f"recognition.{name} must be positive")
        if self.program_max_steps > PROGRAM_MAX_STEPS_LIMIT:
            raise ValueError(
                "recognition.program_max_steps exceeds the reviewed maximum "
                f"of {PROGRAM_MAX_STEPS_LIMIT}"
            )
        if self.program_max_segmentations > PROGRAM_MAX_SEGMENTATIONS_LIMIT:
            raise ValueError(
                "recognition.program_max_segmentations exceeds the reviewed maximum "
                f"of {PROGRAM_MAX_SEGMENTATIONS_LIMIT}"
            )
        if self.bias_vocabulary not in {"off", "command", "command_plus_context"}:
            raise ValueError(
                "recognition.bias_vocabulary must be one of: "
                "off, command, command_plus_context"
            )


@dataclass(frozen=True)
class AppConfig:
    audio: AudioConfig
    endpointing: EndpointingConfig
    debug: DebugConfig
    models: ModelsConfig = field(default_factory=ModelsConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    explanation: ExplanationConfig = field(default_factory=ExplanationConfig)
    commands: CommandsConfig = field(default_factory=CommandsConfig)
    hotkeys: HotkeysConfig = field(default_factory=HotkeysConfig)
    overlay_font: OverlayFontConfig = field(default_factory=OverlayFontConfig)
    show: ShowConfig = field(default_factory=ShowConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    directives: DirectivesConfig = field(default_factory=DirectivesConfig)
    insertion: InsertionConfig = field(default_factory=InsertionConfig)
    transcription: TranscriptionConfig = field(
        default_factory=TranscriptionConfig
    )
    context: ContextConfig = field(default_factory=ContextConfig)
    # Display-only, so it is deliberately absent from configuration_generation.
    context_status: ContextStatusConfig = field(default_factory=ContextStatusConfig)
    actions: ActionsConfig = field(default_factory=ActionsConfig)
    phonetics: PhoneticsConfig = field(default_factory=PhoneticsConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    lexicon: LexiconConfig = field(default_factory=LexiconConfig)
    applications: ApplicationsConfig = field(default_factory=ApplicationsConfig)
    directive_catalog: DirectiveCatalog = field(
        default_factory=load_default_directive_catalog
    )
    insertion_policy: InsertionPolicyConfiguration = field(
        default_factory=_load_default_insertion_policy_config
    )
    application_catalog: BuiltinApplicationCatalog = field(
        default_factory=_load_default_application_catalog_config
    )
    transcription_guidelines: TranscriptionGuidelineConfiguration = field(
        default_factory=_load_default_transcription_guideline_config
    )
    casing_lexicon: CasingLexicon = field(
        default_factory=_load_default_casing_lexicon_config
    )
    # The locale's spoken word counts: homophone rarity, and the source of
    # `common_words` below.
    word_frequencies: WordFrequencies = field(
        default_factory=_load_default_word_frequencies_config
    )
    # Derived in __post_init__ from `word_frequencies` at
    # lexicon.scoring.common_word_min_count, so it can never disagree with them.
    common_words: WordList = field(init=False)
    # Learned-correction context stop list; its digest is in the counting basis.
    stopwords: WordList = field(default_factory=_load_default_stopwords_config)
    spoken_punctuation_catalog: SpokenPunctuationCatalog = field(
        default_factory=_load_default_spoken_punctuation_config
    )
    number_catalog: NumberCatalog = field(
        default_factory=_load_default_number_catalog_config
    )
    homophone_catalog: HomophoneCatalog = field(
        default_factory=_load_default_homophone_catalog_config
    )
    # M200: how close phones sound, for sound-alike corrections. Optional per
    # locale: None removes the close-vocabulary pass.
    phone_distances: PhoneDistances | None = field(
        default_factory=_load_default_phone_distances_config
    )
    # M200: the generated sound-alike lists, header read and body unparsed.
    # Optional per locale: None leaves `correct that` without shipped sound-alikes.
    sound_alikes: SoundAlikes | None = field(
        default_factory=_load_default_sound_alikes_config
    )
    replacement_catalog: ReplacementCatalog = field(
        default_factory=_load_default_replacement_catalog_config
    )
    # The effective commands (built-in packs plus the user's commands.json),
    # loaded in __post_init__ for `commands` unless already loaded for it.
    command_catalog: CommandCatalog | None = field(default=None, compare=False, repr=False)
    command_pack_digest: str = ""
    configuration_generation: str = ""

    def __post_init__(self) -> None:
        from voice_muffin.applications.catalog import BuiltinApplicationCatalog
        from voice_muffin.commands.characters import (
            CHARACTER_VOCABULARY_LOCALE,
        )
        from voice_muffin.insertion.model import InsertionPolicyConfiguration
        from voice_muffin.number_parsing import NumberCatalog
        from voice_muffin.transcription.model import (
            TranscriptionGuidelineConfiguration,
        )
        from voice_muffin.transcription.punctuation import (
            SpokenPunctuationCatalog,
        )
        from voice_muffin.transcription.replacements import ReplacementCatalog

        if not isinstance(self.hotkeys, HotkeysConfig):
            raise TypeError("hotkeys must be a HotkeysConfig")
        if not isinstance(self.whisper, WhisperConfig):
            raise TypeError("whisper must be a WhisperConfig")
        if not isinstance(self.overlay_font, OverlayFontConfig):
            raise TypeError("overlay_font must be an OverlayFontConfig")
        if not isinstance(self.show, ShowConfig):
            raise TypeError("show must be a ShowConfig")
        if not isinstance(self.grid, GridConfig):
            raise TypeError("grid must be a GridConfig")
        if not isinstance(self.models, ModelsConfig):
            raise TypeError("models must be a ModelsConfig")
        if not isinstance(self.context_status, ContextStatusConfig):
            raise TypeError("context_status must be a ContextStatusConfig")
        if not isinstance(self.lexicon, LexiconConfig):
            raise TypeError("lexicon must be a LexiconConfig")
        from voice_muffin.lexicon.common_words import WordList as _WordList
        from voice_muffin.lexicon.word_frequencies import (
            WordFrequencies as _WordFrequencies,
        )

        if not isinstance(self.word_frequencies, _WordFrequencies):
            raise TypeError("word_frequencies must be a WordFrequencies")
        if not isinstance(self.stopwords, _WordList):
            raise TypeError("stopwords must be a WordList")
        if self.models.selected_definition.provider_id == "whisper":
            if self.audio.sample_rate != 16000:
                raise ValueError(
                    "audio.sample_rate must be 16000 when "
                    "models.quality_model selects whisper"
                )
            if self.audio.channels != 1:
                raise ValueError(
                    "audio.channels must be 1 when "
                    "models.quality_model selects whisper"
                )
        if self.context.uia_call_timeout_ms > self.actions.semantic_timeout_ms:
            raise ValueError(
                "context.uia_call_timeout_ms must be less than or equal to "
                "actions.semantic_timeout_ms"
            )
        if (
            self.actions.max_live_text_utf16_units
            > self.transcription.max_render_chars
        ):
            raise ValueError(
                "actions.max_live_text_utf16_units must not exceed the pure "
                "transcription.max_render_chars ceiling"
            )
        if not isinstance(self.directive_catalog, DirectiveCatalog):
            raise TypeError("directive_catalog must be a DirectiveCatalog")
        if self.directive_catalog.locale != self.directives.locale:
            raise ValueError(
                "configured directive locale differs from the loaded catalog locale"
            )
        if not isinstance(
            self.insertion_policy,
            InsertionPolicyConfiguration,
        ):
            raise TypeError(
                "insertion_policy must be validated insertion configuration"
            )
        if not isinstance(self.application_catalog, BuiltinApplicationCatalog):
            raise TypeError("application_catalog must be a BuiltinApplicationCatalog")
        if not isinstance(
            self.transcription_guidelines,
            TranscriptionGuidelineConfiguration,
        ):
            raise TypeError(
                "transcription_guidelines must be validated guideline "
                "configuration"
            )
        guideline_locale = self.transcription_guidelines.baseline.locale
        if guideline_locale.casefold() != self.directives.locale.casefold():
            raise ValueError(
                "configured directive locale differs from the loaded "
                "transcription-guideline baseline"
            )
        if not isinstance(
            self.spoken_punctuation_catalog,
            SpokenPunctuationCatalog,
        ):
            raise TypeError(
                "spoken_punctuation_catalog must be a SpokenPunctuationCatalog"
            )
        selected_locale = self.directives.locale.casefold()
        if self.spoken_punctuation_catalog.locale.casefold() != selected_locale:
            raise ValueError(
                "configured directive locale differs from spoken punctuation locale"
            )
        if not isinstance(self.number_catalog, NumberCatalog):
            raise TypeError("number_catalog must be a NumberCatalog")
        if self.number_catalog.locale.casefold() != selected_locale:
            raise ValueError(
                "configured directive locale differs from number catalog locale"
            )
        from voice_muffin.transcription.homophones import HomophoneCatalog

        if not isinstance(self.homophone_catalog, HomophoneCatalog):
            raise TypeError("homophone_catalog must be a HomophoneCatalog")
        if self.homophone_catalog.locale.casefold() != selected_locale:
            raise ValueError("configured directive locale differs from homophone catalog locale")
        if self.stopwords.locale.casefold() != selected_locale:
            raise ValueError("configured directive locale differs from stop list locale")
        from voice_muffin.phonetics.sound_distance import PhoneDistances as _PhoneDistances

        if self.phone_distances is not None:
            if not isinstance(self.phone_distances, _PhoneDistances):
                raise TypeError("phone_distances must be a PhoneDistances or None")
            if self.phone_distances.locale.casefold() != selected_locale:
                raise ValueError(
                    "configured directive locale differs from phone distance table locale"
                )
        from voice_muffin.lexicon.sound_alikes import SoundAlikes as _SoundAlikes

        if self.sound_alikes is not None:
            if not isinstance(self.sound_alikes, _SoundAlikes):
                raise TypeError("sound_alikes must be a SoundAlikes or None")
            if self.sound_alikes.locale.casefold() != selected_locale:
                raise ValueError(
                    "configured directive locale differs from sound-alike list locale"
                )
        if self.word_frequencies.locale.casefold() != selected_locale:
            raise ValueError(
                "configured directive locale differs from word frequency list locale"
            )
        object.__setattr__(
            self,
            "common_words",
            self.word_frequencies.common_words(
                self.lexicon.scoring.common_word_min_count
            ),
        )
        if not isinstance(self.replacement_catalog, ReplacementCatalog):
            raise TypeError("replacement_catalog must be a ReplacementCatalog")
        if self.replacement_catalog.locale.casefold() != selected_locale:
            raise ValueError(
                "configured directive locale differs from replacement catalog locale"
            )
        if CHARACTER_VOCABULARY_LOCALE.casefold() != selected_locale:
            raise ValueError(
                "configured directive locale differs from finite character "
                "vocabulary locale"
            )
        from voice_muffin.commands.user_layer import load_effective_commands

        catalog = self.command_catalog
        # Loaded once per configuration: `replace()` reruns this and keeps a
        # catalog that still matches, so only a changed [commands] reloads.
        if catalog is None or not catalog.loaded_for(
            self.commands.packs_dir, self.commands.data_dir, self.directive_catalog
        ):
            catalog = load_effective_commands(
                self.commands.packs_dir,
                self.commands.data_dir,
                directive_catalog=self.directive_catalog,
            )
            object.__setattr__(self, "command_catalog", catalog)
        # The identity of exactly the commands compiled above.
        object.__setattr__(self, "command_pack_digest", catalog.digest)
        object.__setattr__(
            self,
            "configuration_generation",
            _configuration_generation(self),
        )


SettingsState: TypeAlias = Literal["disabled", "absent", "applied", "rejected"]
# Raises ValueError for a mapping whose writable locations are unsafe here.
PathPolicy: TypeAlias = Callable[[Mapping[str, Any]], None]
_PERSONAL_STORE_FAILURE = "voice_muffin_personal_store_failure"


class SettingsFallbackError(ValueError):
    """The personal settings were rejected and the base configuration failed too."""

    def __init__(self, overlay_error: BaseException, base_error: BaseException) -> None:
        self.overlay_error = overlay_error
        self.base_error = base_error
        super().__init__(
            f"personal settings rejected ({type(overlay_error).__name__}: {overlay_error}); "
            f"base configuration also failed ({type(base_error).__name__}: {base_error})"
        )


@dataclass(frozen=True)
class Acceleration:
    enabled: bool = False
    accepted_offer: str | None = None


def _acceleration(raw: Mapping[str, Any]) -> Acceleration:
    table = raw.get("acceleration", {})
    if not isinstance(table, dict) or set(table) - {"enabled", "accepted_offer"}:
        raise ValueError("invalid [acceleration] table or unknown key")
    enabled = table.get("enabled", False)
    if type(enabled) is not bool:
        raise TypeError("acceleration.enabled must be a boolean")
    digest = table.get("accepted_offer")
    if "accepted_offer" in table and (
            not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest)):
        raise ValueError("acceleration.accepted_offer must be a lowercase SHA-256")
    return Acceleration(enabled, digest)


@dataclass(frozen=True, eq=False)
class SettingsLoad:
    """One configuration load and its evidence (M138).

    Kept beside the runtime environment, outside AppConfig equality and the
    configuration generation. `overlay_bytes` is None when the overlay is
    absent, disabled, or could not be read.
    """

    config: AppConfig
    base_path: Path
    base_bytes: bytes
    base_mapping: Mapping[str, Any]
    overlay_path: Path | None
    state: SettingsState
    overlay_bytes: bytes | None = None
    overrides: tuple[SettingsOverride, ...] = ()
    acceleration: Acceleration = Acceleration()
    error: BaseException | None = None

    @property
    def write_allowed(self) -> bool:
        """A save may start from this snapshot: never over a rejected or bypassed file."""

        return self.overlay_path is not None and self.state in {"absent", "applied"}


def load_config(
    path: str | Path = DEFAULT_CONFIG_PATH,
    *,
    overlay_path: Path | None = None,
    punctuation_data_dir: Path | None = None,
    base_punctuation_only: bool = False,
    command_packs_dir: Path | None = None,
    command_data_dir: Path | None = None,
) -> AppConfig:
    """Load and validate a configuration together with the catalogs it selects.

    `overlay_path` names an optional personal settings file merged onto the
    base before validation; see `load_settings` for its failure policy.
    `punctuation_data_dir` is a developer override of the punctuation user
    folder alone; it leaves the configured value untouched.
    `base_punctuation_only` ignores the user document, so a manager can open and
    repair a document that keeps the runtime from starting.
    `command_packs_dir` and `command_data_dir` override `[commands] packs_dir`
    and `data_dir` in the configuration itself, so its identity names them.
    """

    return load_settings(
        path,
        overlay_path=overlay_path,
        punctuation_data_dir=punctuation_data_dir,
        base_punctuation_only=base_punctuation_only,
        command_packs_dir=command_packs_dir,
        command_data_dir=command_data_dir,
    ).config


def load_settings(
    path: str | Path = DEFAULT_CONFIG_PATH,
    *,
    overlay_path: Path | None = None,
    path_policy: PathPolicy | None = None,
    punctuation_data_dir: Path | None = None,
    base_punctuation_only: bool = False,
    command_packs_dir: Path | None = None,
    command_data_dir: Path | None = None,
) -> SettingsLoad:
    """Load the base and the optional overlay once, with the startup fallback.

    An unreadable, invalid or unsafe overlay is rejected as a whole and the
    base is used alone. Base failures, unsafe base locations and broken
    personal stores are never retried with something else.
    """

    base_path = resolve_config_path(path)
    base_bytes = base_path.read_bytes()
    overlay: bytes | None = None
    overlay_error: BaseException | None = None
    if overlay_path is not None:
        try:
            overlay = read_overlay_bytes(overlay_path)
        except OSError as exc:
            overlay_error = exc
    return _settings_from_bytes(
        base_path,
        base_bytes,
        overlay_path,
        overlay,
        overlay_error=overlay_error,
        strict=False,
        path_policy=path_policy,
        options=_LoadOptions(
            punctuation_data_dir, base_punctuation_only, command_packs_dir, command_data_dir
        ),
    )


def load_candidate_settings(
    base_path: Path,
    base_bytes: bytes,
    overlay_path: Path,
    overlay_bytes: bytes,
    *,
    path_policy: PathPolicy | None = None,
    punctuation_data_dir: Path | None = None,
    command_packs_dir: Path | None = None,
    command_data_dir: Path | None = None,
) -> SettingsLoad:
    """Validate an in-memory overlay candidate strictly: any failure raises."""

    return _settings_from_bytes(
        base_path,
        base_bytes,
        overlay_path,
        overlay_bytes,
        overlay_error=None,
        strict=True,
        path_policy=path_policy,
        options=_LoadOptions(punctuation_data_dir, False, command_packs_dir, command_data_dir),
    )


def personal_store_failure(exc: BaseException) -> bool:
    """Whether a load failed inside a personal store rather than in the settings."""

    return bool(getattr(exc, _PERSONAL_STORE_FAILURE, False))


def _mark_personal_store_failure(exc: BaseException) -> None:
    try:
        setattr(exc, _PERSONAL_STORE_FAILURE, True)
    except AttributeError:
        pass


@dataclass(frozen=True)
class _LoadOptions:
    punctuation_data_dir: Path | None
    base_punctuation_only: bool
    command_packs_dir: Path | None
    command_data_dir: Path | None

    def build(self, raw: dict[str, Any], *, base_punctuation_only: bool | None = None) -> AppConfig:
        return _load_config_mapping(
            raw,
            punctuation_data_dir=self.punctuation_data_dir,
            base_punctuation_only=(
                self.base_punctuation_only if base_punctuation_only is None else base_punctuation_only
            ),
            command_packs_dir=self.command_packs_dir,
            command_data_dir=self.command_data_dir,
        )


def _settings_from_bytes(
    base_path: Path,
    base_bytes: bytes,
    overlay_path: Path | None,
    overlay_bytes: bytes | None,
    *,
    overlay_error: BaseException | None,
    strict: bool,
    path_policy: PathPolicy | None,
    options: _LoadOptions,
) -> SettingsLoad:
    # Base errors stand on their own and are never retried with the overlay.
    base_raw = decode_toml(base_bytes, base_path)
    preference = _acceleration(base_raw)
    if path_policy is not None:
        path_policy(base_raw)

    def result(state: SettingsState, config: AppConfig, **fields: Any) -> SettingsLoad:
        return SettingsLoad(config, base_path, base_bytes, base_raw, overlay_path, state,
                            acceleration=preference, **fields)

    if overlay_path is None:
        return result("disabled", options.build(base_raw))
    if overlay_bytes is None and overlay_error is None:
        return result("absent", options.build(base_raw))
    error = overlay_error
    if error is None:
        assert overlay_bytes is not None
        try:
            overlay_raw = decode_toml(overlay_bytes, overlay_path)
            merged = merge_mappings(base_raw, overlay_raw)
            if path_policy is not None:
                # The merged writable values are checked before any store opens.
                path_policy(merged)
            config = options.build(merged)
            preference = _acceleration(merged)
        except Exception as exc:
            if strict or personal_store_failure(exc):
                raise
            error = exc
        else:
            # The base must also stand alone, so the fallback stays available.
            # Skipping its personal punctuation keeps an unused folder out of it.
            options.build(base_raw, base_punctuation_only=True)
            return result(
                "applied",
                config,
                overlay_bytes=overlay_bytes,
                overrides=overlay_overrides(base_raw, overlay_raw),
            )
    if strict:
        raise error
    try:
        config = options.build(base_raw)
    except Exception as base_exc:
        if personal_store_failure(base_exc):
            raise
        raise SettingsFallbackError(error, base_exc) from base_exc
    return result("rejected", config, overlay_bytes=overlay_bytes, error=error)


def load_config_text(
    source: str,
    *,
    punctuation_data_dir: Path | None = None,
    command_packs_dir: Path | None = None,
    command_data_dir: Path | None = None,
) -> AppConfig:
    """Parse an in-memory candidate with the same validation as a file load."""

    if not isinstance(source, str):
        raise TypeError("configuration source must be a string")
    return _load_config_mapping(
        tomllib.loads(source),
        punctuation_data_dir=punctuation_data_dir,
        command_packs_dir=command_packs_dir,
        command_data_dir=command_data_dir,
    )


def resolve_config_path(path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    config_path = Path(path)
    if config_path == DEFAULT_CONFIG_PATH and not config_path.exists():
        config_path = locate_default_config()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return config_path


def _load_config_mapping(
    raw: dict[str, Any],
    *,
    punctuation_data_dir: Path | None = None,
    base_punctuation_only: bool = False,
    command_packs_dir: Path | None = None,
    command_data_dir: Path | None = None,
) -> AppConfig:
    from voice_muffin.applications.catalog import (
        load_application_catalog,
        load_default_application_catalog,
    )
    from voice_muffin.insertion.policy import (
        load_default_insertion_policy,
        load_insertion_policy,
    )
    from voice_muffin.lexicon.sound_alikes import load_default_sound_alikes
    from voice_muffin.lexicon.word_frequencies import load_default_word_frequencies
    from voice_muffin.phonetics.sound_distance import load_default_phone_distances
    from voice_muffin.recognition.casing import (
        load_casing_lexicon,
        load_default_casing_lexicon,
    )
    from voice_muffin.transcription.guidelines import (
        load_default_transcription_guidelines,
        load_transcription_guidelines,
    )
    from voice_muffin.transcription.homophones import load_default_homophone_catalog
    from voice_muffin.transcription.punctuation_store import (
        load_base_spoken_punctuation,
        load_effective_spoken_punctuation,
    )
    from voice_muffin.transcription.replacements import (
        load_default_replacement_catalog,
        load_replacement_catalog,
    )

    if not isinstance(raw, dict):
        raise TypeError("Config root must be a TOML table")
    _acceleration(raw)
    unknown_root = sorted(set(raw) - _CONFIG_ROOT_SECTIONS - _LEGACY_CONFIG_KEYS)
    if unknown_root:
        raise ValueError(
            f"Unknown top-level config key(s): {', '.join(unknown_root)}"
        )
    if "voice_mode" in raw:
        voice_mode = raw["voice_mode"]
        if not isinstance(voice_mode, str):
            raise TypeError("legacy voice_mode must be a string")
        if voice_mode.strip().casefold() != "mixed":
            raise ValueError(
                "legacy voice_mode cannot select another topology; "
                "only mixed is supported"
            )

    context = _load_context_config(_section(raw, "context"))
    actions = _load_actions_config(_section(raw, "actions"))
    recognition = _load_recognition_config(_section(raw, "recognition"))
    directives = DirectivesConfig(**_section(raw, "directives"))
    insertion = InsertionConfig(**_section(raw, "insertion"))
    transcription = TranscriptionConfig(
        **_section(raw, "transcription")
    )
    catalog = (
        load_default_directive_catalog()
        if Path(directives.catalog_path) == DEFAULT_DIRECTIVE_CATALOG_PATH
        else load_directive_catalog(directives.catalog_path)
    )
    # AppConfig repeats this check. It runs here first so a locale the
    # directive catalog does not serve reports that mismatch, rather than a
    # missing per-locale data file loaded below.
    if catalog.locale != directives.locale:
        raise ValueError(
            "configured directive locale differs from the loaded catalog locale"
        )
    insertion_policy = (
        load_default_insertion_policy()
        if Path(insertion.context_rules_path)
        == DEFAULT_INSERTION_POLICY_PATH
        else load_insertion_policy(insertion.context_rules_path)
    )
    transcription_guidelines = (
        load_default_transcription_guidelines()
        if Path(transcription.guidelines_path)
        == DEFAULT_TRANSCRIPTION_GUIDELINES_PATH
        else load_transcription_guidelines(
            transcription.guidelines_path
        )
    )
    casing_lexicon = (
        load_default_casing_lexicon()
        if Path(recognition.casing.lexicon_path) == DEFAULT_CASING_LEXICON_PATH
        else load_casing_lexicon(recognition.casing.lexicon_path)
    )
    # The user's own punctuation layer resolves here, so the compiler and the
    # renderer share one effective catalog and one matching identity.
    if base_punctuation_only:
        spoken_punctuation_catalog = load_base_spoken_punctuation(transcription)
    else:
        try:
            spoken_punctuation_catalog = load_effective_spoken_punctuation(
                transcription, data_dir=punctuation_data_dir
            )
        except Exception as exc:
            # A broken personal document is not a settings error: falling back
            # to another folder would hide it from the repair path (M138).
            _mark_personal_store_failure(exc)
            raise
    number_catalog = _load_default_number_catalog_config()
    # A custom directory selects one complete catalog; it is never merged with
    # the shipped files.
    replacement_catalog = (
        load_default_replacement_catalog()
        if Path(transcription.replacements_dir) == DEFAULT_REPLACEMENTS_DIR
        else load_replacement_catalog(
            transcription.replacements_dir, locale=directives.locale
        )
    )
    commands = _load_commands_config(_section(raw, "commands"))
    # Folded into the configuration, unlike the other data-dir overrides: which
    # commands exist is part of the configuration generation. Kept as given,
    # never resolved, so identities compare across install trees.
    if command_packs_dir is not None:
        commands = replace(commands, packs_dir=str(command_packs_dir))
    if command_data_dir is not None:
        commands = replace(commands, data_dir=str(command_data_dir))
    applications = ApplicationsConfig(**_section(raw, "applications"))
    application_catalog = (
        load_default_application_catalog()
        if Path(applications.catalog_dir) == DEFAULT_APPLICATIONS_DIR
        else load_application_catalog(applications.catalog_dir)
    )
    return AppConfig(
        audio=AudioConfig(**_section(raw, "audio")),
        endpointing=EndpointingConfig(**_section(raw, "endpointing")),
        debug=DebugConfig(**_section(raw, "debug")),
        models=ModelsConfig(**_section(raw, "models")),
        whisper=WhisperConfig(**_section(raw, "whisper")),
        explanation=ExplanationConfig(**_section(raw, "explanation")),
        commands=commands,
        hotkeys=_load_hotkeys_config(_section(raw, "hotkeys")),
        overlay_font=_load_overlay_font_config(_section(raw, "overlay_font")),
        show=_load_show_config(_section(raw, "show")),
        grid=GridConfig(**_section(raw, "grid")),
        directives=directives,
        insertion=insertion,
        transcription=transcription,
        context=context,
        context_status=_load_context_status_config(_section(raw, "context_status")),
        actions=actions,
        phonetics=PhoneticsConfig(**_section(raw, "phonetics")),
        recognition=recognition,
        lexicon=_load_lexicon_config(_section(raw, "lexicon")),
        applications=applications,
        directive_catalog=catalog,
        insertion_policy=insertion_policy,
        application_catalog=application_catalog,
        transcription_guidelines=transcription_guidelines,
        casing_lexicon=casing_lexicon,
        # Per locale, so another language only adds its file; a missing one
        # fails the load naming the path it looked for.
        word_frequencies=load_default_word_frequencies(directives.locale),
        spoken_punctuation_catalog=spoken_punctuation_catalog,
        number_catalog=number_catalog,
        homophone_catalog=load_default_homophone_catalog(directives.locale),
        phone_distances=load_default_phone_distances(directives.locale),
        sound_alikes=load_default_sound_alikes(directives.locale),
        replacement_catalog=replacement_catalog,
    )


def locate_default_config() -> Path:
    if DEFAULT_CONFIG_PATH.is_file():
        return DEFAULT_CONFIG_PATH
    source_path = Path(__file__).resolve().parents[3] / DEFAULT_CONFIG_PATH
    if source_path.is_file():
        return source_path
    try:
        installed_distribution = distribution("voice-muffin")
    except PackageNotFoundError:
        installed_distribution = None
    if installed_distribution is not None:
        direct = Path(
            str(
                installed_distribution.locate_file(
                    DEFAULT_CONFIG_PATH.as_posix()
                )
            )
        )
        if direct.is_file():
            return direct
        expected_parts = DEFAULT_CONFIG_PATH.parts
        for installed_file in installed_distribution.files or ():
            if installed_file.parts[-len(expected_parts) :] != expected_parts:
                continue
            candidate = Path(
                str(installed_distribution.locate_file(installed_file))
            )
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        "Default config not found in source or installed data: "
        f"{DEFAULT_CONFIG_PATH}"
    )


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise TypeError(f"Config section [{name}] must be a table")
    return value


def _load_commands_config(raw: dict[str, Any]) -> CommandsConfig:
    values = dict(raw)
    modifiers = values.get("auto_release_modifiers", CommandsConfig.auto_release_modifiers)
    if not isinstance(modifiers, list | tuple) or not all(
        isinstance(modifier, str) for modifier in modifiers
    ):
        raise TypeError("commands.auto_release_modifiers must be a list of modifier names")

    unknown = sorted(set(modifiers) - _KNOWN_MODIFIER_NAMES)
    if unknown:
        known = ", ".join(sorted(_KNOWN_MODIFIER_NAMES))
        raise ValueError(
            "commands.auto_release_modifiers contains unknown modifier "
            f"name(s): {', '.join(unknown)}; expected only: {known}"
        )

    values["auto_release_modifiers"] = tuple(modifiers)
    return CommandsConfig(**values)


def _load_hotkeys_config(raw: dict[str, Any]) -> HotkeysConfig:
    values = dict(raw)
    if "mic_toggle" in values:
        values["mic_toggle"] = parse_hotkey_binding(values["mic_toggle"])
    return HotkeysConfig(**values)


def _load_overlay_font_config(raw: dict[str, Any]) -> OverlayFontConfig:
    values = dict(raw)
    legacy = values.pop("scale_multipliers", None)
    if legacy is not None:
        # The short-lived shared key remains readable while independent policies
        # let current profiles tune Grid and Show without coupling them.
        values.setdefault("grid_scale_multipliers", legacy)
        values.setdefault("show_scale_multipliers", legacy)
    return OverlayFontConfig(**values)


def _load_show_config(raw: dict[str, Any]) -> ShowConfig:
    values = dict(raw)
    legacy_font_size = values.pop("badge_font_dip", None)
    if legacy_font_size is not None:
        # Show has always treated this as a 100%-scale pixel height, not as a
        # continuously DPI-scaled DIP; keep old profiles readable under the honest name.
        values.setdefault("font_size_px", legacy_font_size)
    legacy = values.pop("badge_overlap_threshold_px", None)
    if legacy is not None:
        # The former horizontal threshold had an implicit bounds-sized Y check;
        # migrate it to equal explicit center thresholds instead of restoring that bug.
        values.setdefault("badge_overlap_threshold_x_px", legacy)
        values.setdefault("badge_overlap_threshold_y_px", legacy)
    return ShowConfig(**values)


def _load_context_config(raw: dict[str, Any]) -> ContextConfig:
    config = ContextConfig(**raw)

    for name in ("enabled", "speculative", "attach_window_precondition"):
        if not isinstance(getattr(config, name), bool):
            raise TypeError(f"context.{name} must be a boolean")

    for name in ("capture_timeout_ms", "max_capture_threads", "uia_call_timeout_ms"):
        _validate_context_bound(config, name, allow_zero=False)

    for name in (
        "max_prefetch_age_ms",
        "selection_max_chars",
        "surrounding_before_chars",
        "surrounding_after_chars",
        "full_document_max_chars",
        "value_preview_max_chars",
        "retry_yield_ms",
        "recent_actions_history",
    ):
        _validate_context_bound(config, name, allow_zero=True)

    if config.uia_call_timeout_ms > config.capture_timeout_ms:
        raise ValueError(
            "context.uia_call_timeout_ms must be less than or equal to "
            "context.capture_timeout_ms"
        )
    # A retry yield that could never fit alongside one provider call inside a
    # capture is a misconfiguration; fail at load, not silently at runtime.
    if config.retry_yield_ms + config.uia_call_timeout_ms > config.capture_timeout_ms:
        raise ValueError(
            "context.retry_yield_ms plus context.uia_call_timeout_ms must not "
            "exceed context.capture_timeout_ms"
        )
    if config.speculative and config.max_capture_threads < 2:
        raise ValueError(
            "context.max_capture_threads must be at least 2 when context.speculative is true"
        )

    return config


def _load_context_status_config(raw: dict[str, Any]) -> ContextStatusConfig:
    return ContextStatusConfig(**raw)


def _load_actions_config(raw: dict[str, Any]) -> ActionsConfig:
    return ActionsConfig(**raw)


def _load_lexicon_config(raw: dict[str, Any]) -> LexiconConfig:
    values = dict(raw)
    for name, factory in (
        ("scoring", LexiconScoringConfig),
        ("learning", LexiconLearningConfig),
        ("chooser", LexiconChooserConfig),
        ("sound_alikes", LexiconSoundAlikesConfig),
        ("gate", LexiconGateConfig),
    ):
        table = values.pop(name, {})
        if not isinstance(table, dict):
            raise TypeError(f"Config section [lexicon.{name}] must be a table")
        values[name] = factory(**table)
    return LexiconConfig(**values)


def _load_recognition_config(raw: dict[str, Any]) -> RecognitionConfig:
    values = dict(raw)
    quality_raw = values.pop("quality", {})
    if not isinstance(quality_raw, dict):
        raise TypeError("Config section [recognition.quality] must be a table")
    if "bias_vocabulary" in values:
        value = values["bias_vocabulary"]
        if not isinstance(value, str):
            raise TypeError("recognition.bias_vocabulary must be a string")
        values["bias_vocabulary"] = normalize_bias_vocabulary(value)
    casing_raw = values.pop("casing", {})
    if not isinstance(casing_raw, dict):
        raise TypeError("Config section [recognition.casing] must be a table")
    values["quality"] = QualityRecognitionConfig(**quality_raw)
    values["casing"] = CasingRepairConfig(**casing_raw)
    return RecognitionConfig(**values)


def normalize_bias_vocabulary(value: str) -> BiasVocabularyMode:
    normalized = value.strip().casefold().replace("-", "_")
    if normalized not in {"off", "command", "command_plus_context"}:
        raise ValueError(
            "bias vocabulary must be one of: off, command, command-plus-context"
        )
    return cast(BiasVocabularyMode, normalized)


def _validate_context_bound(
    config: ContextConfig,
    name: str,
    *,
    allow_zero: bool,
) -> None:
    value = getattr(config, name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"context.{name} must be an integer")
    if value < 0 or (value == 0 and not allow_zero):
        requirement = "non-negative" if allow_zero else "positive"
        raise ValueError(f"context.{name} must be {requirement}")


def _configuration_generation(config: AppConfig) -> str:
    from voice_muffin.commands.characters import (
        CHARACTER_VOCABULARY_LOCALE,
        DEFAULT_CHARACTER_VOCABULARY,
    )

    character_identity = tuple(
        {
            "id": value.stable_id,
            "kind": value.kind,
            "spoken": value.spoken_patterns,
            "output": value.output,
        }
        for value in DEFAULT_CHARACTER_VOCABULARY
    )
    selected_model = config.models.selected_definition
    manifest = {
        "audio": asdict(config.audio),
        "endpointing": asdict(config.endpointing),
        "debug": asdict(config.debug),
        "models": {
            "vosk_small_path": config.models.vosk_small_path,
            "quality_model": selected_model.model_id,
            "quality_model_path": config.models.selected_path,
            "quality_provider": selected_model.provider_id,
            "fast_finalize_timeout_ms": selected_model.fast_finalize_timeout_ms,
            "payload_finalize_timeout_ms": (
                selected_model.payload_finalize_timeout_ms
            ),
        },
        "commands": asdict(config.commands),
        "hotkeys": {
            "mic_toggle": (
                None
                if config.hotkeys.mic_toggle is None
                else str(config.hotkeys.mic_toggle)
            ),
        },
        "overlay_font": asdict(config.overlay_font),
        "directives": asdict(config.directives),
        "insertion": asdict(config.insertion),
        "transcription": asdict(config.transcription),
        "context": asdict(config.context),
        "actions": asdict(config.actions),
        "phonetics": asdict(config.phonetics),
        # The gate limits steer a developer benchmark and can never reach
        # runtime, so they stay out of the cross-stage basis check.
        "lexicon": {
            key: value
            for key, value in asdict(config.lexicon).items()
            if key != "gate"
        },
        "grid": asdict(config.grid),
        "recognition": asdict(config.recognition),
        "directive_catalog": asdict(config.directive_catalog.identity),
        "insertion_policy": {
            "schema_version": config.insertion_policy.schema_version,
            "semantic_digest": config.insertion_policy.semantic_digest,
        },
        "applications": asdict(config.applications),
        # The built-in entries only; the user's own are store contents.
        "application_catalog": {
            "schema_version": config.application_catalog.schema_version,
            "semantic_digest": config.application_catalog.semantic_digest,
        },
        "transcription_guidelines": {
            "schema_version": config.transcription_guidelines.schema_version,
            "semantic_digest": config.transcription_guidelines.semantic_digest,
        },
        "casing_lexicon": {
            "schema_version": config.casing_lexicon.schema_version,
            "semantic_digest": config.casing_lexicon.semantic_digest,
        },
        # The common-word list derives from these counts at the threshold
        # already carried under "lexicon", so the list needs no entry of its own.
        "word_frequencies": {
            "schema_version": config.word_frequencies.schema_version,
            "locale": config.word_frequencies.locale,
            "semantic_digest": config.word_frequencies.semantic_digest,
        },
        # The stop list decides which words land in learned context buckets.
        "stopwords": {
            "schema_version": config.stopwords.schema_version,
            "semantic_digest": config.stopwords.semantic_digest,
        },
        "spoken_punctuation": asdict(
            config.spoken_punctuation_catalog.identity
        ),
        "number_catalog": asdict(config.number_catalog.identity),
        "homophone_catalog": {
            "schema_version": config.homophone_catalog.schema_version,
            "locale": config.homophone_catalog.locale,
            "semantic_digest": config.homophone_catalog.semantic_digest,
        },
        "phone_distances": (
            None
            if config.phone_distances is None
            else {
                "schema_version": config.phone_distances.schema_version,
                "locale": config.phone_distances.locale,
                "semantic_digest": config.phone_distances.semantic_digest,
            }
        ),
        # The header names every input and parameter, and its body digest
        # covers the content, so the header is the whole list's identity.
        "sound_alikes": (
            None if config.sound_alikes is None else config.sound_alikes.header.identity()
        ),
        "replacement_catalog": asdict(config.replacement_catalog.identity),
        "character_vocabulary": {
            "locale": CHARACTER_VOCABULARY_LOCALE,
            "items": character_identity,
        },
        "command_pack_digest": config.command_pack_digest,
    }
    # Inactive provider settings cannot affect runtime behavior or invalidate
    # the stable generation used by existing Vosk-only configurations.
    if selected_model.provider_id == "whisper":
        manifest["whisper"] = asdict(config.whisper)
    encoded = json.dumps(
        manifest,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return f"config-generation:{hashlib.sha256(encoded).hexdigest()}"
