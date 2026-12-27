# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, cast

import yaml

from voice_muffin.context.app_rules import (
    PREDICATE_KEYS,
    ContextPredicate,
    evaluate_context_predicate,
)
from voice_muffin.context.directive_state import directive_state_fingerprint
from voice_muffin.directives.interpreter import DirectiveTransitionProposal
from voice_muffin.insertion.context_view import (
    EndpointFinalContext,
    FinalContextView,
    ObservedFinalContext,
    UnavailableFinalContext,
    final_context_predicate_view,
)
from voice_muffin.number_parsing import MaximumNumberScale
from voice_muffin.transcription.model import (
    GUIDELINE_PROPERTY_PATHS,
    CapitalizationGuidelines,
    CapitalizationOverlay,
    CardinalNumberGuidelines,
    CardinalNumberOverlay,
    CardinalNumberStyle,
    ContextGuidelineOverlay,
    DecimalNumberGuidelines,
    DecimalNumberOverlay,
    DecimalNumberStyle,
    DirectiveGuidelineOverlay,
    DirectiveStatePropertySource,
    EffectiveTranscriptionGuidelines,
    ExplicitOperationOverlay,
    GroupingNumberGuidelines,
    GroupingNumberOverlay,
    GuidelineContextSource,
    GuidelinePropertyPath,
    GuidelinePropertySource,
    NamedGuidelineOverlay,
    NumberGuidelines,
    NumberOverlay,
    ProfileGuidelineOverlay,
    PunctuationGuidelines,
    PunctuationOverlay,
    SpacingGuidelines,
    SpacingOverlay,
    TranscriptionGuidelineConfiguration,
    TranscriptionGuidelineOverlay,
    TranscriptionGuidelines,
    YearNumberGuidelines,
    YearNumberOverlay,
    YearNumberStyle,
)

DEFAULT_TRANSCRIPTION_GUIDELINES_PATH = Path(
    "config/transcription/base.en-US.yaml"
)
TRANSCRIPTION_CONTEXT_OVERLAY_LIMIT = 64
TRANSCRIPTION_PROFILE_LIMIT = 32
_PROPERTY_ORDER: tuple[GuidelinePropertyPath, ...] = (
    "capitalization.sentence_initial_caps",
    "capitalization.after_terminal_punctuation",
    "spacing.smart_word_boundary",
    "numbers.automatic",
    "numbers.cardinal.style",
    "numbers.cardinal.mixed_minimum",
    "numbers.cardinal.maximum_scale",
    "numbers.decimal.style",
    "numbers.decimal.separator",
    "numbers.decimal.maximum_fraction_digits",
    "numbers.grouping.enabled",
    "numbers.grouping.separator",
    "numbers.grouping.sizes",
    "numbers.grouping.minimum_integer_digits",
    "numbers.year.style",
    "numbers.year.minimum",
    "numbers.year.maximum",
    "numbers.year.grouping",
    "punctuation.spoken_punctuation_enabled",
)
_RESERVED_OVERLAY_IDS = frozenset({"directive-state"})


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[object, object]:
    loader.flatten_mapping(node)
    result: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise ValueError(
                "transcription-guideline mapping keys must be scalar"
            ) from exc
        if duplicate:
            raise ValueError(
                f"duplicate transcription-guideline mapping key: {key!r}"
            )
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


class TranscriptionGuidelineResolver:
    """Resolve the exact seven M17 layers with per-property provenance."""

    def __init__(
        self,
        configuration: TranscriptionGuidelineConfiguration,
    ) -> None:
        if not isinstance(
            configuration,
            TranscriptionGuidelineConfiguration,
        ):
            raise TypeError(
                "guideline resolver requires validated configuration"
            )
        self.configuration = configuration

    def resolve(
        self,
        final_context: FinalContextView,
        transition: DirectiveTransitionProposal,
        *,
        configuration_generation: str,
        explicit_operation: ExplicitOperationOverlay | None = None,
    ) -> EffectiveTranscriptionGuidelines:
        if isinstance(final_context, UnavailableFinalContext):
            raise TypeError(
                "cannot resolve guidelines without required target evidence: "
                f"{final_context.reason}"
            )
        if not isinstance(
            final_context,
            EndpointFinalContext | ObservedFinalContext,
        ):
            raise TypeError("guideline final context is invalid")
        if not isinstance(transition, DirectiveTransitionProposal):
            raise TypeError(
                "guideline resolution requires a DirectiveTransitionProposal"
            )
        identity = final_context.identity
        if transition.identity is not identity:
            raise ValueError(
                "guideline transition must carry the selected identity object"
            )
        if (
            transition.before
            != final_context.endpoint_context.voice_muffin.directive_state
        ):
            raise ValueError(
                "guideline transition before-state differs from the endpoint "
                "directive state"
            )
        if (
            not isinstance(configuration_generation, str)
            or not configuration_generation.strip()
        ):
            raise ValueError(
                "guideline configuration_generation must not be empty"
            )
        generation = configuration_generation.strip()
        if transition.configuration_generation != generation:
            raise ValueError(
                "guideline configuration generation differs from transition"
            )
        state = transition.effective_for_text
        effective_fingerprint = directive_state_fingerprint(state)
        if (
            transition.effective_state_fingerprint
            != effective_fingerprint
        ):
            raise ValueError(
                "guideline directive-state fingerprint differs from transition"
            )
        state_fingerprint = transition.timeline_state_fingerprint
        if explicit_operation is not None and not isinstance(
            explicit_operation,
            ExplicitOperationOverlay,
        ):
            raise TypeError("explicit operation overlay is invalid")

        requested_locale = (
            final_context.endpoint_context.voice_muffin.locale
        )
        baseline, fallback_used = self._select_baseline(requested_locale)
        property_values: dict[GuidelinePropertyPath, object] = {
            "capitalization.sentence_initial_caps": (
                baseline.capitalization.sentence_initial_caps
            ),
            "capitalization.after_terminal_punctuation": (
                baseline.capitalization.after_terminal_punctuation
            ),
            "spacing.smart_word_boundary": (
                baseline.spacing.smart_word_boundary
            ),
            **_number_property_values(baseline.numbers),
            "punctuation.spoken_punctuation_enabled": (
                baseline.punctuation.spoken_punctuation_enabled
            ),
        }
        sources: dict[GuidelinePropertyPath, str] = {
            path: baseline.id for path in _PROPERTY_ORDER
        }
        applied: list[str] = [baseline.id]

        # Layer 2: configured user defaults.
        if self.configuration.user_defaults is not None:
            self._apply_overlay(
                self.configuration.user_defaults,
                property_values,
                sources,
                applied,
            )

        # Layer 3: active profile.
        active_profile = (
            final_context.endpoint_context.voice_muffin.active_profile_id
            .strip()
            .casefold()
        )
        profile = next(
            (
                value.overlay
                for value in self.configuration.profiles
                if value.profile_id == active_profile
            ),
            None,
        )
        if profile is not None:
            self._apply_overlay(
                profile,
                property_values,
                sources,
                applied,
            )

        # Layer 4: endpoint overlays.  On an observed target the projection
        # deliberately exposes only transaction-level locale/profile facts.
        endpoint_view = final_context_predicate_view(
            final_context,
            source="endpoint",
        )
        self._apply_context_layer(
            self.configuration.endpoint_overlays,
            endpoint_view,
            property_values,
            sources,
            applied,
        )

        # Layer 5: successful fresh-observation overlays.
        if isinstance(final_context, ObservedFinalContext):
            observation_view = final_context_predicate_view(
                final_context,
                source="execution_observation",
            )
            self._apply_context_layer(
                self.configuration.observation_overlays,
                observation_view,
                property_values,
                sources,
                applied,
            )

        # Layer 6: exact effective directive state.  These are typed pending
        # transformations, not speculative concrete formatting properties.
        directive_overlay = DirectiveGuidelineOverlay(
            caps=state.caps,
            next_token_case=state.next_token_case,
            word_join=state.word_join,
            suppress_next_boundary=state.suppress_next_boundary,
            next_number_style=state.next_number_style,
            literal_next=state.literal_next,
            sources=tuple(
                DirectiveStatePropertySource(
                    origin.state_slot,
                    origin.origin_id,
                )
                for origin in state.provenance
            ),
        )
        if directive_overlay.has_active_override:
            if "directive-state" in applied:
                raise ValueError(
                    "configured overlay id collides with directive-state layer"
                )
            applied.append("directive-state")

        # Layer 7: reserved explicit current-operation instruction.
        if explicit_operation is not None:
            if explicit_operation.id in applied:
                raise ValueError(
                    "explicit operation id collides with an applied overlay"
                )
            if explicit_operation.values is not None:
                self._apply_values(
                    explicit_operation.id,
                    explicit_operation.values,
                    property_values,
                    sources,
                )
            applied.append(explicit_operation.id)

        values = TranscriptionGuidelines(
            id=baseline.id,
            locale=baseline.locale,
            capitalization=CapitalizationGuidelines(
                sentence_initial_caps=cast(
                    bool,
                    property_values[
                        "capitalization.sentence_initial_caps"
                    ],
                ),
                after_terminal_punctuation=cast(
                    bool,
                    property_values[
                        "capitalization.after_terminal_punctuation"
                    ],
                ),
            ),
            spacing=SpacingGuidelines(
                cast(
                    str,
                    property_values["spacing.smart_word_boundary"],
                )
            ),
            numbers=_number_guidelines_from_properties(property_values),
            punctuation=PunctuationGuidelines(
                cast(
                    bool,
                    property_values[
                        "punctuation.spoken_punctuation_enabled"
                    ],
                )
            ),
        )
        evidence_id = final_context.target.evidence_id
        return EffectiveTranscriptionGuidelines(
            resolution_id=_resolution_id(
                identity.program_id,
                evidence_id,
                transition.transition_id,
                state_fingerprint,
                generation,
                self.configuration.semantic_digest,
                tuple(applied),
                explicit_operation,
            ),
            identity=identity,
            final_target_evidence_id=evidence_id,
            values=values,
            requested_locale=requested_locale,
            locale_fallback_used=fallback_used,
            applied_overlays=tuple(applied),
            property_sources=tuple(
                GuidelinePropertySource(path, sources[path])
                for path in _PROPERTY_ORDER
            ),
            directive_overlay=directive_overlay,
            directive_transition_id=transition.transition_id,
            directive_state_fingerprint=state_fingerprint,
            configuration_generation=generation,
            explicit_operation_id=(
                None
                if explicit_operation is None
                else explicit_operation.id
            ),
        )

    def _select_baseline(
        self,
        requested_locale: str,
    ) -> tuple[TranscriptionGuidelines, bool]:
        baseline = self.configuration.baseline
        if requested_locale.casefold() == baseline.locale.casefold():
            return baseline, False
        fallback = self.configuration.fallback_locale
        if (
            fallback is not None
            and fallback.casefold() == baseline.locale.casefold()
        ):
            return baseline, True
        raise ValueError(
            "no transcription-guideline baseline or declared fallback for "
            f"locale {requested_locale!r}"
        )

    @staticmethod
    def _apply_context_layer(
        overlays: tuple[ContextGuidelineOverlay, ...],
        view: object,
        property_values: dict[GuidelinePropertyPath, object],
        sources: dict[GuidelinePropertyPath, str],
        applied: list[str],
    ) -> None:
        from voice_muffin.context.app_rules import PredicateContextView

        if not isinstance(view, PredicateContextView):
            raise TypeError("guideline predicate view is invalid")
        for overlay in overlays:
            evaluation = evaluate_context_predicate(overlay.when, view)
            if not evaluation.matches:
                continue
            TranscriptionGuidelineResolver._apply_values(
                overlay.id,
                overlay.values,
                property_values,
                sources,
            )
            applied.append(overlay.id)

    @staticmethod
    def _apply_overlay(
        overlay: NamedGuidelineOverlay,
        property_values: dict[GuidelinePropertyPath, object],
        sources: dict[GuidelinePropertyPath, str],
        applied: list[str],
    ) -> None:
        TranscriptionGuidelineResolver._apply_values(
            overlay.id,
            overlay.values,
            property_values,
            sources,
        )
        applied.append(overlay.id)

    @staticmethod
    def _apply_values(
        overlay_id: str,
        overlay: TranscriptionGuidelineOverlay,
        property_values: dict[GuidelinePropertyPath, object],
        sources: dict[GuidelinePropertyPath, str],
    ) -> None:
        for path, value in overlay.property_values:
            if path not in GUIDELINE_PROPERTY_PATHS:
                raise AssertionError(
                    f"unregistered guideline property path: {path}"
                )
            property_values[path] = value
            sources[path] = overlay_id


def load_transcription_guidelines(
    path: str | Path,
) -> TranscriptionGuidelineConfiguration:
    guidelines_path = Path(path)
    try:
        with guidelines_path.open("r", encoding="utf-8") as handle:
            raw = yaml.load(handle, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"invalid transcription-guideline YAML: {exc}"
        ) from exc
    return guideline_configuration_from_data(raw)


def load_default_transcription_guidelines(
) -> TranscriptionGuidelineConfiguration:
    return load_transcription_guidelines(
        locate_default_transcription_guidelines()
    )


def locate_default_transcription_guidelines() -> Path:
    if DEFAULT_TRANSCRIPTION_GUIDELINES_PATH.is_file():
        return DEFAULT_TRANSCRIPTION_GUIDELINES_PATH
    source_tree_path = (
        Path(__file__).resolve().parents[3]
        / DEFAULT_TRANSCRIPTION_GUIDELINES_PATH
    )
    if source_tree_path.is_file():
        return source_tree_path
    installed = _locate_installed_guidelines()
    if installed is not None:
        return installed
    raise FileNotFoundError(
        "Default transcription guidelines not found in source or installed "
        f"data: {DEFAULT_TRANSCRIPTION_GUIDELINES_PATH}"
    )


def guideline_configuration_from_data(
    raw: object,
) -> TranscriptionGuidelineConfiguration:
    root = _require_mapping(raw, "transcription guidelines")
    _require_exact_keys(
        root,
        required={
            "schema_version",
            "locale",
            "baseline",
            "context_overlays",
        },
        optional={"fallback_locale", "user_defaults", "profiles"},
        context="transcription guidelines",
    )
    if root["schema_version"] != 2 or type(root["schema_version"]) is not int:
        raise ValueError(
            "transcription-guideline schema_version must be 2; schema 1 is unsupported"
        )
    locale = root["locale"]
    if not isinstance(locale, str):
        raise TypeError("transcription-guideline locale must be a string")
    baseline = _load_baseline(root["baseline"], locale=locale)
    fallback_locale = root.get("fallback_locale")
    if fallback_locale is not None and not isinstance(
        fallback_locale,
        str,
    ):
        raise TypeError(
            "transcription-guideline fallback_locale must be a string"
        )
    user_defaults = (
        None
        if "user_defaults" not in root
        else _load_named_overlay(
            root["user_defaults"],
            context="user_defaults",
        )
    )
    profiles_raw = root.get("profiles", [])
    if not isinstance(profiles_raw, list):
        raise TypeError("transcription profiles must be an ordered list")
    if len(profiles_raw) > TRANSCRIPTION_PROFILE_LIMIT:
        raise ValueError(
            "transcription profiles exceed the reviewed 32-profile bound"
        )
    profiles: list[ProfileGuidelineOverlay] = []
    for index, value in enumerate(profiles_raw):
        mapping = _require_mapping(
            value,
            f"transcription profile {index}",
        )
        _require_exact_keys(
            mapping,
            required={"profile_id", "id", "values"},
            optional=set(),
            context=f"transcription profile {index}",
        )
        profile_id = mapping["profile_id"]
        overlay_id = mapping["id"]
        if not isinstance(profile_id, str) or not isinstance(
            overlay_id,
            str,
        ):
            raise TypeError(
                "transcription profile profile_id and id must be strings"
            )
        profiles.append(
            ProfileGuidelineOverlay(
                profile_id,
                NamedGuidelineOverlay(
                    overlay_id,
                    _load_overlay_values(
                        mapping["values"],
                        context=f"transcription profile {index} values",
                    ),
                ),
            )
        )

    context_layers = _require_mapping(
        root["context_overlays"],
        "context_overlays",
    )
    _require_exact_keys(
        context_layers,
        required={"endpoint", "execution_observation"},
        optional=set(),
        context="context_overlays",
    )
    endpoint = _load_context_overlays(
        context_layers["endpoint"],
        source="endpoint",
    )
    observed = _load_context_overlays(
        context_layers["execution_observation"],
        source="execution_observation",
    )
    all_ids = [
        baseline.id,
        *([] if user_defaults is None else [user_defaults.id]),
        *(value.overlay.id for value in profiles),
        *(value.id for value in endpoint),
        *(value.id for value in observed),
    ]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError(
            "baseline and guideline overlay ids must be globally unique"
        )
    reserved = set(all_ids) & _RESERVED_OVERLAY_IDS
    if reserved:
        raise ValueError(
            "guideline configuration uses reserved overlay ids: "
            + ", ".join(sorted(reserved))
        )
    draft = TranscriptionGuidelineConfiguration(
        2,
        baseline,
        fallback_locale,
        user_defaults,
        tuple(profiles),
        endpoint,
        observed,
        "0" * 64,
    )
    return replace(draft, semantic_digest=_semantic_digest(draft))


def _load_baseline(
    raw: object,
    *,
    locale: str,
) -> TranscriptionGuidelines:
    mapping = _require_mapping(raw, "guideline baseline")
    _require_exact_keys(
        mapping,
        required={
            "id",
            "capitalization",
            "spacing",
            "numbers",
            "punctuation",
        },
        optional=set(),
        context="guideline baseline",
    )
    baseline_id = mapping["id"]
    if not isinstance(baseline_id, str):
        raise TypeError("guideline baseline id must be a string")
    capitalization = _require_mapping(
        mapping["capitalization"],
        "baseline capitalization",
    )
    _require_exact_keys(
        capitalization,
        required={
            "sentence_initial_caps",
            "after_terminal_punctuation",
        },
        optional=set(),
        context="baseline capitalization",
    )
    spacing = _require_mapping(mapping["spacing"], "baseline spacing")
    _require_exact_keys(
        spacing,
        required={"smart_word_boundary"},
        optional=set(),
        context="baseline spacing",
    )
    numbers = _require_mapping(mapping["numbers"], "baseline numbers")
    _require_exact_keys(
        numbers,
        required={"automatic", "cardinal", "decimal", "grouping", "year"},
        optional=set(),
        context="baseline numbers",
    )
    cardinal = _require_mapping(numbers["cardinal"], "baseline number cardinal")
    _require_exact_keys(
        cardinal,
        required={"style", "mixed_minimum", "maximum_scale"},
        optional=set(),
        context="baseline number cardinal",
    )
    decimal = _require_mapping(numbers["decimal"], "baseline number decimal")
    _require_exact_keys(
        decimal,
        required={"style", "separator", "maximum_fraction_digits"},
        optional=set(),
        context="baseline number decimal",
    )
    grouping = _require_mapping(numbers["grouping"], "baseline number grouping")
    _require_exact_keys(
        grouping,
        required={"enabled", "separator", "sizes", "minimum_integer_digits"},
        optional=set(),
        context="baseline number grouping",
    )
    year = _require_mapping(numbers["year"], "baseline number year")
    _require_exact_keys(
        year,
        required={"style", "minimum", "maximum", "grouping"},
        optional=set(),
        context="baseline number year",
    )
    punctuation = _require_mapping(
        mapping["punctuation"],
        "baseline punctuation",
    )
    _require_exact_keys(
        punctuation,
        required={"spoken_punctuation_enabled"},
        optional=set(),
        context="baseline punctuation",
    )
    return TranscriptionGuidelines(
        id=baseline_id,
        locale=locale,
        capitalization=CapitalizationGuidelines(
            sentence_initial_caps=_require_bool(
                capitalization["sentence_initial_caps"],
                "baseline sentence_initial_caps",
            ),
            after_terminal_punctuation=_require_bool(
                capitalization["after_terminal_punctuation"],
                "baseline after_terminal_punctuation",
            ),
        ),
        spacing=SpacingGuidelines(
            _require_string(
                spacing["smart_word_boundary"],
                "baseline smart_word_boundary",
            )
        ),
        numbers=NumberGuidelines(
            automatic=_require_bool(
                numbers["automatic"],
                "baseline numbers automatic",
            ),
            cardinal=CardinalNumberGuidelines(
                style=_cardinal_number_style(
                    cardinal["style"],
                    "baseline cardinal style",
                ),
                mixed_minimum=_bounded_int(
                    cardinal["mixed_minimum"],
                    "baseline cardinal mixed_minimum",
                    minimum=0,
                    maximum=999_999_999,
                ),
                maximum_scale=_maximum_number_scale(
                    cardinal["maximum_scale"],
                    "baseline cardinal maximum_scale",
                ),
            ),
            decimal=DecimalNumberGuidelines(
                style=_decimal_number_style(
                    decimal["style"],
                    "baseline decimal style",
                ),
                separator=_require_string(
                    decimal["separator"],
                    "baseline decimal separator",
                ),
                maximum_fraction_digits=_bounded_int(
                    decimal["maximum_fraction_digits"],
                    "baseline decimal maximum_fraction_digits",
                    minimum=1,
                    maximum=12,
                ),
            ),
            grouping=GroupingNumberGuidelines(
                enabled=_require_bool(
                    grouping["enabled"],
                    "baseline grouping enabled",
                ),
                separator=_require_string(
                    grouping["separator"],
                    "baseline grouping separator",
                ),
                sizes=_grouping_sizes(
                    grouping["sizes"],
                    "baseline grouping sizes",
                ),
                minimum_integer_digits=_bounded_int(
                    grouping["minimum_integer_digits"],
                    "baseline grouping minimum_integer_digits",
                    minimum=1,
                    maximum=12,
                ),
            ),
            year=YearNumberGuidelines(
                style=_year_number_style(
                    year["style"],
                    "baseline year style",
                ),
                minimum=_bounded_int(
                    year["minimum"],
                    "baseline year minimum",
                    minimum=0,
                    maximum=999_999_999,
                ),
                maximum=_bounded_int(
                    year["maximum"],
                    "baseline year maximum",
                    minimum=0,
                    maximum=999_999_999,
                ),
                grouping=_require_bool(
                    year["grouping"],
                    "baseline year grouping",
                ),
            ),
        ),
        punctuation=PunctuationGuidelines(
            _require_bool(
                punctuation["spoken_punctuation_enabled"],
                "baseline spoken_punctuation_enabled",
            )
        ),
    )


def _load_named_overlay(
    raw: object,
    *,
    context: str,
) -> NamedGuidelineOverlay:
    mapping = _require_mapping(raw, context)
    _require_exact_keys(
        mapping,
        required={"id", "values"},
        optional=set(),
        context=context,
    )
    overlay_id = mapping["id"]
    if not isinstance(overlay_id, str):
        raise TypeError(f"{context} id must be a string")
    return NamedGuidelineOverlay(
        overlay_id,
        _load_overlay_values(
            mapping["values"],
            context=f"{context} values",
        ),
    )


def _load_context_overlays(
    raw: object,
    *,
    source: GuidelineContextSource,
) -> tuple[ContextGuidelineOverlay, ...]:
    if not isinstance(raw, list):
        raise TypeError(
            f"{source} context overlays must be an ordered list"
        )
    if len(raw) > TRANSCRIPTION_CONTEXT_OVERLAY_LIMIT:
        raise ValueError(
            f"{source} context overlays exceed the reviewed 64-overlay bound"
        )
    overlays: list[ContextGuidelineOverlay] = []
    for index, value in enumerate(raw):
        context = f"{source} context overlay {index}"
        mapping = _require_mapping(value, context)
        _require_exact_keys(
            mapping,
            required={"id", "when", "values"},
            optional=set(),
            context=context,
        )
        overlay_id = mapping["id"]
        if not isinstance(overlay_id, str):
            raise TypeError(f"{context} id must be a string")
        overlays.append(
            ContextGuidelineOverlay(
                overlay_id,
                source,
                _load_predicate(
                    mapping["when"],
                    context=f"{context} when",
                ),
                _load_overlay_values(
                    mapping["values"],
                    context=f"{context} values",
                ),
            )
        )
    return tuple(overlays)


def _load_overlay_values(
    raw: object,
    *,
    context: str,
) -> TranscriptionGuidelineOverlay:
    mapping = _require_mapping(raw, context)
    unknown = set(mapping) - {
        "capitalization",
        "spacing",
        "numbers",
        "punctuation",
    }
    if unknown:
        raise ValueError(
            f"{context} contains unknown groups: "
            + ", ".join(sorted(str(value) for value in unknown))
        )
    if not mapping:
        raise ValueError(f"{context} must not be empty")
    capitalization = None
    if "capitalization" in mapping:
        values = _require_mapping(
            mapping["capitalization"],
            f"{context} capitalization",
        )
        _require_subset_keys(
            values,
            allowed={
                "sentence_initial_caps",
                "after_terminal_punctuation",
            },
            context=f"{context} capitalization",
        )
        capitalization = CapitalizationOverlay(
            sentence_initial_caps=(
                None
                if "sentence_initial_caps" not in values
                else _require_bool(
                    values["sentence_initial_caps"],
                    f"{context} sentence_initial_caps",
                )
            ),
            after_terminal_punctuation=(
                None
                if "after_terminal_punctuation" not in values
                else _require_bool(
                    values["after_terminal_punctuation"],
                    f"{context} after_terminal_punctuation",
                )
            ),
        )
    spacing = None
    if "spacing" in mapping:
        values = _require_mapping(
            mapping["spacing"],
            f"{context} spacing",
        )
        _require_subset_keys(
            values,
            allowed={"smart_word_boundary"},
            context=f"{context} spacing",
        )
        spacing = SpacingOverlay(
            _require_string(
                values["smart_word_boundary"],
                f"{context} smart_word_boundary",
            )
        )
    numbers = None
    if "numbers" in mapping:
        values = _require_mapping(
            mapping["numbers"],
            f"{context} numbers",
        )
        numbers = _load_number_overlay(
            values,
            context=f"{context} numbers",
        )
    punctuation = None
    if "punctuation" in mapping:
        values = _require_mapping(
            mapping["punctuation"],
            f"{context} punctuation",
        )
        _require_subset_keys(
            values,
            allowed={"spoken_punctuation_enabled"},
            context=f"{context} punctuation",
        )
        punctuation = PunctuationOverlay(
            _require_bool(
                values["spoken_punctuation_enabled"],
                f"{context} spoken_punctuation_enabled",
            )
        )
    return TranscriptionGuidelineOverlay(
        capitalization=capitalization,
        spacing=spacing,
        numbers=numbers,
        punctuation=punctuation,
    )


def _load_predicate(raw: object, *, context: str) -> ContextPredicate:
    mapping = _require_mapping(raw, context)
    unknown = set(mapping) - PREDICATE_KEYS
    if unknown:
        raise ValueError(
            f"{context} contains unknown predicate keys: "
            + ", ".join(sorted(str(value) for value in unknown))
        )
    if not mapping:
        raise ValueError(f"{context} must not be empty")
    if not all(isinstance(key, str) for key in mapping):
        raise TypeError(f"{context} keys must be strings")
    return ContextPredicate(**cast(dict[str, Any], mapping))


def _semantic_digest(
    configuration: TranscriptionGuidelineConfiguration,
) -> str:
    baseline = configuration.baseline

    def overlay(value: TranscriptionGuidelineOverlay) -> dict[str, object]:
        return {
            path: property_value
            for path, property_value in value.property_values
        }

    def contextual(
        value: ContextGuidelineOverlay,
    ) -> dict[str, object]:
        return {
            "id": value.id,
            "source": value.source,
            "when": {
                key: getattr(value.when, key)
                for key in sorted(value.when.configured_keys)
            },
            "values": overlay(value.values),
        }

    canonical = {
        "schema_version": 2,
        "baseline": {
            "id": baseline.id,
            "locale": baseline.locale,
            "values": {
                "capitalization.sentence_initial_caps": (
                    baseline.capitalization.sentence_initial_caps
                ),
                "capitalization.after_terminal_punctuation": (
                    baseline.capitalization.after_terminal_punctuation
                ),
                "spacing.smart_word_boundary": (
                    baseline.spacing.smart_word_boundary
                ),
                **_number_property_values(baseline.numbers),
                "punctuation.spoken_punctuation_enabled": (
                    baseline.punctuation.spoken_punctuation_enabled
                ),
            },
        },
        "fallback_locale": configuration.fallback_locale,
        "user_defaults": (
            None
            if configuration.user_defaults is None
            else {
                "id": configuration.user_defaults.id,
                "values": overlay(configuration.user_defaults.values),
            }
        ),
        "profiles": [
            {
                "profile_id": value.profile_id,
                "id": value.overlay.id,
                "values": overlay(value.overlay.values),
            }
            for value in configuration.profiles
        ],
        "endpoint_overlays": [
            contextual(value) for value in configuration.endpoint_overlays
        ],
        "observation_overlays": [
            contextual(value)
            for value in configuration.observation_overlays
        ],
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(
        b"voice-muffin.transcription-guidelines.v2\0" + encoded
    ).hexdigest()


def _resolution_id(
    program_id: str,
    evidence_id: str,
    transition_id: str,
    state_fingerprint: str,
    generation: str,
    configuration_digest: str,
    applied: tuple[str, ...],
    explicit_operation: ExplicitOperationOverlay | None,
) -> str:
    explicit_basis = (
        None
        if explicit_operation is None
        else {
            "id": explicit_operation.id,
            "values": (
                None
                if explicit_operation.values is None
                else {
                    path: value
                    for path, value in (
                        explicit_operation.values.property_values
                    )
                }
            ),
            "force_exact_spelling": (
                explicit_operation.force_exact_spelling
            ),
            "literal": explicit_operation.literal,
        }
    )
    material = "\0".join(
        (
            program_id,
            evidence_id,
            transition_id,
            state_fingerprint,
            generation,
            configuration_digest,
            ",".join(applied),
            json.dumps(
                explicit_basis,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
        )
    ).encode("utf-8")
    digest = sha256(
        b"voice-muffin.m17.guideline-resolution\0" + material
    ).hexdigest()
    return f"guidelines:{digest[:32]}"


def _locate_installed_guidelines() -> Path | None:
    try:
        installed_distribution = distribution("voice-muffin")
    except PackageNotFoundError:
        return None
    direct = Path(
        str(
            installed_distribution.locate_file(
                DEFAULT_TRANSCRIPTION_GUIDELINES_PATH.as_posix()
            )
        )
    )
    if direct.is_file():
        return direct
    expected = DEFAULT_TRANSCRIPTION_GUIDELINES_PATH.parts
    for installed_file in installed_distribution.files or ():
        if installed_file.parts[-len(expected) :] != expected:
            continue
        path = Path(
            str(installed_distribution.locate_file(installed_file))
        )
        if path.is_file():
            return path
    return None


def _cardinal_number_style(raw: object, context: str) -> CardinalNumberStyle:
    value = _require_string(raw, context).strip().casefold()
    if value not in {"spoken", "mixed", "digits"}:
        raise ValueError(
            f"{context} must be spoken, mixed, or digits"
        )
    return cast(CardinalNumberStyle, value)


def _decimal_number_style(raw: object, context: str) -> DecimalNumberStyle:
    value = _require_string(raw, context).strip().casefold()
    if value not in {"spoken", "digits"}:
        raise ValueError(f"{context} must be spoken or digits")
    return cast(DecimalNumberStyle, value)


def _year_number_style(raw: object, context: str) -> YearNumberStyle:
    value = _require_string(raw, context).strip().casefold()
    if value not in {"spoken", "digits"}:
        raise ValueError(f"{context} must be spoken or digits")
    return cast(YearNumberStyle, value)


def _maximum_number_scale(raw: object, context: str) -> MaximumNumberScale:
    value = _require_string(raw, context).strip().casefold()
    if value not in {"hundred", "thousand", "million"}:
        raise ValueError(f"{context} must be hundred, thousand, or million")
    return cast(MaximumNumberScale, value)


def _bounded_int(
    raw: object,
    context: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise TypeError(f"{context} must be an integer")
    if not minimum <= raw <= maximum:
        raise ValueError(f"{context} must be between {minimum} and {maximum}")
    return raw


def _grouping_sizes(raw: object, context: str) -> tuple[int, ...]:
    if not isinstance(raw, list) or not raw:
        raise TypeError(f"{context} must be a nonempty integer list")
    if len(raw) > 4 or any(
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 1 <= value <= 4
        for value in raw
    ):
        raise ValueError(f"{context} must contain one to four values from 1 to 4")
    return tuple(raw)


def _number_property_values(
    value: NumberGuidelines,
) -> dict[GuidelinePropertyPath, object]:
    return {
        "numbers.automatic": value.automatic,
        "numbers.cardinal.style": value.cardinal.style,
        "numbers.cardinal.mixed_minimum": value.cardinal.mixed_minimum,
        "numbers.cardinal.maximum_scale": value.cardinal.maximum_scale,
        "numbers.decimal.style": value.decimal.style,
        "numbers.decimal.separator": value.decimal.separator,
        "numbers.decimal.maximum_fraction_digits": (
            value.decimal.maximum_fraction_digits
        ),
        "numbers.grouping.enabled": value.grouping.enabled,
        "numbers.grouping.separator": value.grouping.separator,
        "numbers.grouping.sizes": value.grouping.sizes,
        "numbers.grouping.minimum_integer_digits": (
            value.grouping.minimum_integer_digits
        ),
        "numbers.year.style": value.year.style,
        "numbers.year.minimum": value.year.minimum,
        "numbers.year.maximum": value.year.maximum,
        "numbers.year.grouping": value.year.grouping,
    }


def _number_guidelines_from_properties(
    values: Mapping[GuidelinePropertyPath, object],
) -> NumberGuidelines:
    return NumberGuidelines(
        automatic=cast(bool, values["numbers.automatic"]),
        cardinal=CardinalNumberGuidelines(
            style=cast(
                CardinalNumberStyle,
                values["numbers.cardinal.style"],
            ),
            mixed_minimum=cast(
                int,
                values["numbers.cardinal.mixed_minimum"],
            ),
            maximum_scale=cast(
                MaximumNumberScale,
                values["numbers.cardinal.maximum_scale"],
            ),
        ),
        decimal=DecimalNumberGuidelines(
            style=cast(
                DecimalNumberStyle,
                values["numbers.decimal.style"],
            ),
            separator=cast(str, values["numbers.decimal.separator"]),
            maximum_fraction_digits=cast(
                int,
                values["numbers.decimal.maximum_fraction_digits"],
            ),
        ),
        grouping=GroupingNumberGuidelines(
            enabled=cast(bool, values["numbers.grouping.enabled"]),
            separator=cast(str, values["numbers.grouping.separator"]),
            sizes=cast(tuple[int, ...], values["numbers.grouping.sizes"]),
            minimum_integer_digits=cast(
                int,
                values["numbers.grouping.minimum_integer_digits"],
            ),
        ),
        year=YearNumberGuidelines(
            style=cast(YearNumberStyle, values["numbers.year.style"]),
            minimum=cast(int, values["numbers.year.minimum"]),
            maximum=cast(int, values["numbers.year.maximum"]),
            grouping=cast(bool, values["numbers.year.grouping"]),
        ),
    )


def _load_number_overlay(
    values: Mapping[object, object],
    *,
    context: str,
) -> NumberOverlay:
    _require_subset_keys(
        values,
        allowed={"automatic", "cardinal", "decimal", "grouping", "year"},
        context=context,
    )
    cardinal = None
    if "cardinal" in values:
        raw = _require_mapping(values["cardinal"], f"{context} cardinal")
        _require_subset_keys(
            raw,
            allowed={"style", "mixed_minimum", "maximum_scale"},
            context=f"{context} cardinal",
        )
        cardinal = CardinalNumberOverlay(
            style=(
                None
                if "style" not in raw
                else _cardinal_number_style(raw["style"], f"{context} cardinal style")
            ),
            mixed_minimum=(
                None
                if "mixed_minimum" not in raw
                else _bounded_int(
                    raw["mixed_minimum"],
                    f"{context} cardinal mixed_minimum",
                    minimum=0,
                    maximum=999_999_999,
                )
            ),
            maximum_scale=(
                None
                if "maximum_scale" not in raw
                else _maximum_number_scale(
                    raw["maximum_scale"],
                    f"{context} cardinal maximum_scale",
                )
            ),
        )
    decimal = None
    if "decimal" in values:
        raw = _require_mapping(values["decimal"], f"{context} decimal")
        _require_subset_keys(
            raw,
            allowed={"style", "separator", "maximum_fraction_digits"},
            context=f"{context} decimal",
        )
        decimal = DecimalNumberOverlay(
            style=(
                None
                if "style" not in raw
                else _decimal_number_style(raw["style"], f"{context} decimal style")
            ),
            separator=(
                None
                if "separator" not in raw
                else _require_string(raw["separator"], f"{context} decimal separator")
            ),
            maximum_fraction_digits=(
                None
                if "maximum_fraction_digits" not in raw
                else _bounded_int(
                    raw["maximum_fraction_digits"],
                    f"{context} decimal maximum_fraction_digits",
                    minimum=1,
                    maximum=12,
                )
            ),
        )
    grouping = None
    if "grouping" in values:
        raw = _require_mapping(values["grouping"], f"{context} grouping")
        _require_subset_keys(
            raw,
            allowed={"enabled", "separator", "sizes", "minimum_integer_digits"},
            context=f"{context} grouping",
        )
        grouping = GroupingNumberOverlay(
            enabled=(
                None
                if "enabled" not in raw
                else _require_bool(raw["enabled"], f"{context} grouping enabled")
            ),
            separator=(
                None
                if "separator" not in raw
                else _require_string(raw["separator"], f"{context} grouping separator")
            ),
            sizes=(
                None
                if "sizes" not in raw
                else _grouping_sizes(raw["sizes"], f"{context} grouping sizes")
            ),
            minimum_integer_digits=(
                None
                if "minimum_integer_digits" not in raw
                else _bounded_int(
                    raw["minimum_integer_digits"],
                    f"{context} grouping minimum_integer_digits",
                    minimum=1,
                    maximum=12,
                )
            ),
        )
    year = None
    if "year" in values:
        raw = _require_mapping(values["year"], f"{context} year")
        _require_subset_keys(
            raw,
            allowed={"style", "minimum", "maximum", "grouping"},
            context=f"{context} year",
        )
        year = YearNumberOverlay(
            style=(
                None
                if "style" not in raw
                else _year_number_style(raw["style"], f"{context} year style")
            ),
            minimum=(
                None
                if "minimum" not in raw
                else _bounded_int(
                    raw["minimum"],
                    f"{context} year minimum",
                    minimum=0,
                    maximum=999_999_999,
                )
            ),
            maximum=(
                None
                if "maximum" not in raw
                else _bounded_int(
                    raw["maximum"],
                    f"{context} year maximum",
                    minimum=0,
                    maximum=999_999_999,
                )
            ),
            grouping=(
                None
                if "grouping" not in raw
                else _require_bool(raw["grouping"], f"{context} year grouping")
            ),
        )
    return NumberOverlay(
        automatic=(
            None
            if "automatic" not in values
            else _require_bool(values["automatic"], f"{context} automatic")
        ),
        cardinal=cardinal,
        decimal=decimal,
        grouping=grouping,
        year=year,
    )


def _require_bool(raw: object, context: str) -> bool:
    if type(raw) is not bool:
        raise TypeError(f"{context} must be a boolean")
    return raw


def _require_string(raw: object, context: str) -> str:
    if not isinstance(raw, str):
        raise TypeError(f"{context} must be a string")
    return raw


def _require_mapping(
    raw: object,
    context: str,
) -> Mapping[object, object]:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{context} must be a mapping")
    return raw


def _require_exact_keys(
    raw: Mapping[object, object],
    *,
    required: set[str],
    optional: set[str],
    context: str,
) -> None:
    if not all(isinstance(key, str) for key in raw):
        raise TypeError(f"{context} keys must be strings")
    keys = cast(set[str], set(raw))
    missing = required - keys
    unknown = keys - required - optional
    if missing:
        raise ValueError(
            f"{context} is missing keys: {', '.join(sorted(missing))}"
        )
    if unknown:
        raise ValueError(
            f"{context} contains unknown keys: {', '.join(sorted(unknown))}"
        )


def _require_subset_keys(
    raw: Mapping[object, object],
    *,
    allowed: set[str],
    context: str,
) -> None:
    if not all(isinstance(key, str) for key in raw):
        raise TypeError(f"{context} keys must be strings")
    keys = cast(set[str], set(raw))
    if not keys:
        raise ValueError(f"{context} must not be empty")
    unknown = keys - allowed
    if unknown:
        raise ValueError(
            f"{context} contains unknown keys: {', '.join(sorted(unknown))}"
        )


__all__ = [
    "DEFAULT_TRANSCRIPTION_GUIDELINES_PATH",
    "TRANSCRIPTION_CONTEXT_OVERLAY_LIMIT",
    "TRANSCRIPTION_PROFILE_LIMIT",
    "TranscriptionGuidelineResolver",
    "guideline_configuration_from_data",
    "load_default_transcription_guidelines",
    "load_transcription_guidelines",
    "locate_default_transcription_guidelines",
]
