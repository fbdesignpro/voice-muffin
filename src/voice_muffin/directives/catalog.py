# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, Literal, TypeAlias, cast

import yaml

from voice_muffin.context.directive_state import (
    CapsMode,
    DirectiveAxis,
    NextTokenCase,
    NumberStyle,
    coerce_directive_axis,
)
from voice_muffin.directives.model import (
    DirectiveHomophone,
    DirectiveLifetime,
    DirectiveSpec,
)
from voice_muffin.spoken_normalization import normalize_utterance

DirectiveCatalogSchemaVersion: TypeAlias = Literal[1]
DEFAULT_DIRECTIVE_CATALOG_PATH = Path("config/directives/en-US.yaml")
DIRECTIVE_CATALOG_MAX_DECLARATIONS = 16
DIRECTIVE_CATALOG_MAX_HOMOPHONES = 16

_STABLE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CAPS_MODES = frozenset({"normal", "initial", "upper", "lower"})
_LIFETIMES = frozenset({"one_shot", "persistent"})


@dataclass(frozen=True)
class SetPersistentCapsEffect:
    value: CapsMode
    kind: Literal["set_persistent_caps"] = field(
        default="set_persistent_caps",
        init=False,
    )

    def __post_init__(self) -> None:
        if self.value not in _CAPS_MODES:
            raise ValueError(f"unsupported persistent capitalization value: {self.value!r}")


@dataclass(frozen=True)
class SuppressNextBoundaryEffect:
    kind: Literal["suppress_next_boundary"] = field(
        default="suppress_next_boundary",
        init=False,
    )


@dataclass(frozen=True)
class SetNextTokenCaseEffect:
    value: NextTokenCase
    kind: Literal["set_next_token_case"] = field(
        default="set_next_token_case",
        init=False,
    )

    def __post_init__(self) -> None:
        if self.value not in {"capitalized", "upper", "lower"}:
            raise ValueError(f"unsupported next-token capitalization: {self.value!r}")


@dataclass(frozen=True)
class SetNextNumberStyleEffect:
    value: NumberStyle
    kind: Literal["set_next_number_style"] = field(
        default="set_next_number_style",
        init=False,
    )

    def __post_init__(self) -> None:
        if self.value != "digits":
            raise ValueError(f"unsupported next-number style: {self.value!r}")


@dataclass(frozen=True)
class SetLiteralNextEffect:
    kind: Literal["set_literal_next"] = field(
        default="set_literal_next",
        init=False,
    )


DirectiveEffect: TypeAlias = (
    SetPersistentCapsEffect
    | SuppressNextBoundaryEffect
    | SetNextTokenCaseEffect
    | SetNextNumberStyleEffect
    | SetLiteralNextEffect
)


@dataclass(frozen=True)
class DirectiveEffectSpec:
    directive_id: str
    axis: DirectiveAxis
    lifetime: DirectiveLifetime
    effect: DirectiveEffect

    def __post_init__(self) -> None:
        if not isinstance(self.directive_id, str) or not _STABLE_ID_RE.fullmatch(self.directive_id):
            raise ValueError("directive effect id must be a stable nonempty identifier")
        if not isinstance(self.axis, str):
            raise TypeError("directive effect axis must be a string")
        object.__setattr__(self, "axis", coerce_directive_axis(self.axis))
        if self.lifetime not in _LIFETIMES:
            raise ValueError(f"unsupported directive lifetime: {self.lifetime!r}")
        if not isinstance(
            self.effect,
            SetPersistentCapsEffect
            | SuppressNextBoundaryEffect
            | SetNextTokenCaseEffect
            | SetNextNumberStyleEffect
            | SetLiteralNextEffect,
        ):
            raise TypeError("directive effect must be a closed effect variant")
        _validate_effect_contract(self.axis, self.lifetime, self.effect)


@dataclass(frozen=True)
class DirectiveCatalogIdentity:
    schema_version: DirectiveCatalogSchemaVersion
    locale: str
    semantic_digest: str

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(
                f"unsupported directive catalog schema version: {self.schema_version!r}"
            )
        if not isinstance(self.locale, str) or not _LOCALE_RE.fullmatch(self.locale):
            raise ValueError(f"unsupported directive catalog locale: {self.locale!r}")
        if not isinstance(self.semantic_digest, str) or not _SHA256_RE.fullmatch(
            self.semantic_digest
        ):
            raise ValueError("directive catalog digest must be a lowercase SHA-256")


@dataclass(frozen=True)
class DirectiveCatalog:
    """One immutable recognition/effect authority for a configured locale."""

    identity: DirectiveCatalogIdentity
    recognition_specs: tuple[DirectiveSpec, ...]
    effects: tuple[DirectiveEffectSpec, ...]
    homophones: tuple[DirectiveHomophone, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.identity, DirectiveCatalogIdentity):
            raise TypeError("directive catalog identity is invalid")
        if (
            not isinstance(self.recognition_specs, tuple)
            or not isinstance(self.effects, tuple)
            or not isinstance(self.homophones, tuple)
        ):
            raise TypeError("directive catalog declarations must be immutable tuples")
        if not self.recognition_specs:
            raise ValueError("directive catalog must contain at least one declaration")
        if len(self.recognition_specs) > DIRECTIVE_CATALOG_MAX_DECLARATIONS:
            raise ValueError("directive catalog exceeds the reviewed declaration bound")
        if not all(isinstance(spec, DirectiveSpec) for spec in self.recognition_specs):
            raise TypeError("directive catalog recognition view is invalid")
        if not all(isinstance(spec, DirectiveEffectSpec) for spec in self.effects):
            raise TypeError("directive catalog effect view is invalid")
        if not all(isinstance(homophone, DirectiveHomophone) for homophone in self.homophones):
            raise TypeError("directive catalog homophone view is invalid")
        if len(self.homophones) > DIRECTIVE_CATALOG_MAX_HOMOPHONES:
            raise ValueError("directive catalog exceeds the reviewed homophone bound")

        recognition_by_id = _unique_by_id(
            self.recognition_specs,
            lambda spec: spec.id,
            "recognition directive",
        )
        effects_by_id = _unique_by_id(
            self.effects,
            lambda spec: spec.directive_id,
            "directive effect",
        )
        if set(recognition_by_id) != set(effects_by_id):
            missing_effects = sorted(set(recognition_by_id) - set(effects_by_id))
            missing_recognition = sorted(set(effects_by_id) - set(recognition_by_id))
            details = []
            if missing_effects:
                details.append(f"missing effects={','.join(missing_effects)}")
            if missing_recognition:
                details.append(f"missing recognition={','.join(missing_recognition)}")
            raise ValueError(
                "directive recognition/effect ids differ"
                + (f": {'; '.join(details)}" if details else "")
            )

        for directive_id, recognition in recognition_by_id.items():
            effect = effects_by_id[directive_id]
            if recognition.axis != effect.axis or recognition.lifetime != effect.lifetime:
                raise ValueError(f"directive {directive_id!r} recognition/effect metadata differs")
        _validate_homophone_contract(
            self.homophones,
            recognition_specs=self.recognition_specs,
        )
        from voice_muffin.directives.matcher import (
            validate_directive_recognition_ambiguity,
        )

        validate_directive_recognition_ambiguity(
            self.recognition_specs,
            self.homophones,
        )
        expected_digest = directive_catalog_semantic_digest(
            schema_version=self.identity.schema_version,
            locale=self.identity.locale,
            recognition_specs=self.recognition_specs,
            effects=self.effects,
            homophones=self.homophones,
        )
        if self.identity.semantic_digest != expected_digest:
            raise ValueError("directive catalog semantic digest does not match its data")

    @property
    def schema_version(self) -> DirectiveCatalogSchemaVersion:
        return self.identity.schema_version

    @property
    def locale(self) -> str:
        return self.identity.locale

    def recognition_for(self, directive_id: str) -> DirectiveSpec:
        return next(spec for spec in self.recognition_specs if spec.id == directive_id)

    def effect_for(self, directive_id: str) -> DirectiveEffectSpec:
        try:
            return next(spec for spec in self.effects if spec.directive_id == directive_id)
        except StopIteration as exc:
            raise KeyError(f"unknown directive id: {directive_id!r}") from exc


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
            raise ValueError("directive catalog mapping keys must be scalar") from exc
        if duplicate:
            raise ValueError(f"duplicate directive catalog key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_directive_catalog(
    path: str | Path,
) -> DirectiveCatalog:
    catalog_path = Path(path)
    try:
        with catalog_path.open("r", encoding="utf-8") as handle:
            raw = yaml.load(handle, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid directive catalog YAML: {exc}") from exc
    return directive_catalog_from_data(raw)


def load_default_directive_catalog() -> DirectiveCatalog:
    return load_directive_catalog(locate_default_directive_catalog())


def locate_default_directive_catalog() -> Path:
    if DEFAULT_DIRECTIVE_CATALOG_PATH.is_file():
        return DEFAULT_DIRECTIVE_CATALOG_PATH

    source_tree_path = Path(__file__).resolve().parents[3] / DEFAULT_DIRECTIVE_CATALOG_PATH
    if source_tree_path.is_file():
        return source_tree_path

    installed_path = _locate_installed_directive_catalog()
    if installed_path is not None:
        return installed_path
    raise FileNotFoundError(
        "Default directive catalog not found in source or installed data: "
        f"{DEFAULT_DIRECTIVE_CATALOG_PATH}"
    )


def _locate_installed_directive_catalog() -> Path | None:
    try:
        installed_distribution = distribution("voice-muffin")
    except PackageNotFoundError:
        return None

    direct_path = Path(
        str(installed_distribution.locate_file(DEFAULT_DIRECTIVE_CATALOG_PATH.as_posix()))
    )
    if direct_path.is_file():
        return direct_path

    expected_parts = DEFAULT_DIRECTIVE_CATALOG_PATH.parts
    for installed_file in installed_distribution.files or ():
        if installed_file.parts[-len(expected_parts) :] != expected_parts:
            continue
        installed_path = Path(str(installed_distribution.locate_file(installed_file)))
        if installed_path.is_file():
            return installed_path
    return None


def directive_catalog_from_data(raw: object) -> DirectiveCatalog:
    root = _require_mapping(raw, "directive catalog")
    _require_exact_keys(
        root,
        required={
            "schema_version",
            "locale",
            "homophones",
            "transcription_directives",
        },
        optional=set(),
        context="directive catalog",
    )
    schema_version = root["schema_version"]
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != 1
    ):
        raise ValueError(f"unsupported directive catalog schema version: {schema_version!r}")
    locale = root["locale"]
    if not isinstance(locale, str) or not _LOCALE_RE.fullmatch(locale):
        raise ValueError(f"unsupported directive catalog locale: {locale!r}")
    homophones = _load_homophones(root["homophones"], locale=locale)
    declarations = _require_mapping(
        root["transcription_directives"],
        "transcription_directives",
    )
    if not declarations:
        raise ValueError("transcription_directives must not be empty")
    if len(declarations) > DIRECTIVE_CATALOG_MAX_DECLARATIONS:
        raise ValueError("directive catalog exceeds the reviewed declaration bound")

    recognition_specs: list[DirectiveSpec] = []
    effect_specs: list[DirectiveEffectSpec] = []
    for directive_id, declaration_raw in declarations.items():
        if not isinstance(directive_id, str) or not _STABLE_ID_RE.fullmatch(directive_id):
            raise ValueError(f"directive id must be a stable nonempty identifier: {directive_id!r}")
        declaration = _require_mapping(
            declaration_raw,
            f"directive {directive_id!r}",
        )
        _require_exact_keys(
            declaration,
            required={"spoken", "axis", "lifetime", "inline", "effect"},
            optional={"priority"},
            context=f"directive {directive_id!r}",
        )
        spoken_by_locale = _require_mapping(
            declaration["spoken"],
            f"directive {directive_id!r} spoken",
        )
        _require_exact_keys(
            spoken_by_locale,
            required={locale},
            optional=set(),
            context=f"directive {directive_id!r} spoken",
        )
        spoken = spoken_by_locale[locale]
        if (
            not isinstance(spoken, list)
            or not spoken
            or not all(isinstance(value, str) for value in spoken)
        ):
            raise TypeError(
                f"directive {directive_id!r} spoken.{locale} must be a nonempty string list"
            )
        axis_raw = declaration["axis"]
        if not isinstance(axis_raw, str):
            raise TypeError(f"directive {directive_id!r} axis must be a string")
        axis = coerce_directive_axis(axis_raw)
        lifetime_raw = declaration["lifetime"]
        if lifetime_raw not in _LIFETIMES:
            raise ValueError(
                f"directive {directive_id!r} has unsupported lifetime: {lifetime_raw!r}"
            )
        lifetime = cast(DirectiveLifetime, lifetime_raw)
        inline = declaration["inline"]
        if type(inline) is not bool:
            raise TypeError(
                f"directive {directive_id!r} inline must be a boolean"
            )
        priority = declaration.get("priority", 0)
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"directive {directive_id!r} priority must be an integer")

        recognition = DirectiveSpec(
            id=directive_id,
            spoken_patterns=tuple(spoken),
            axis=axis,
            lifetime=lifetime,
            inline=inline,
            priority=priority,
        )
        effect = _load_effect(
            directive_id,
            declaration["effect"],
            axis=axis,
            lifetime=lifetime,
        )
        recognition_specs.append(recognition)
        effect_specs.append(effect)

    digest = directive_catalog_semantic_digest(
        schema_version=1,
        locale=locale,
        recognition_specs=tuple(recognition_specs),
        effects=tuple(effect_specs),
        homophones=homophones,
    )
    return DirectiveCatalog(
        identity=DirectiveCatalogIdentity(1, locale, digest),
        recognition_specs=tuple(recognition_specs),
        effects=tuple(effect_specs),
        homophones=homophones,
    )


def directive_catalog_semantic_digest(
    *,
    schema_version: DirectiveCatalogSchemaVersion,
    locale: str,
    recognition_specs: tuple[DirectiveSpec, ...],
    effects: tuple[DirectiveEffectSpec, ...],
    homophones: tuple[DirectiveHomophone, ...],
) -> str:
    effects_by_id = {spec.directive_id: spec for spec in effects}
    declarations: list[dict[str, object]] = []
    for recognition in sorted(recognition_specs, key=lambda spec: spec.id):
        effect_spec = effects_by_id.get(recognition.id)
        if effect_spec is None:
            raise ValueError(f"cannot digest directive {recognition.id!r} without its effect")
        effect: dict[str, object] = {"kind": effect_spec.effect.kind}
        if isinstance(
            effect_spec.effect,
            SetPersistentCapsEffect | SetNextTokenCaseEffect | SetNextNumberStyleEffect,
        ):
            effect["value"] = effect_spec.effect.value
        declarations.append(
            {
                "id": recognition.id,
                "spoken": sorted(recognition.spoken_patterns),
                "axis": recognition.axis,
                "lifetime": recognition.lifetime,
                "inline": recognition.inline,
                "priority": recognition.priority,
                "effect": effect,
            }
        )
    canonical = {
        "schema_version": schema_version,
        "locale": locale,
        "homophones": [
            {
                "observed": homophone.observed_token,
                "canonical": homophone.canonical_token,
            }
            for homophone in sorted(homophones)
        ],
        "transcription_directives": declarations,
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(b"voice-muffin.directive-catalog.v1\0" + encoded).hexdigest()


def _load_effect(
    directive_id: str,
    raw: object,
    *,
    axis: DirectiveAxis,
    lifetime: DirectiveLifetime,
) -> DirectiveEffectSpec:
    effect_data = _require_mapping(raw, f"directive {directive_id!r} effect")
    kind = effect_data.get("kind")
    if kind == "set_persistent_caps":
        _require_exact_keys(
            effect_data,
            required={"kind", "value"},
            optional=set(),
            context=f"directive {directive_id!r} effect",
        )
        value = effect_data["value"]
        if not isinstance(value, str) or value not in _CAPS_MODES:
            raise ValueError(
                f"directive {directive_id!r} has unsupported caps effect value: {value!r}"
            )
        effect: DirectiveEffect = SetPersistentCapsEffect(cast(CapsMode, value))
    elif kind == "suppress_next_boundary":
        _require_exact_keys(
            effect_data,
            required={"kind"},
            optional=set(),
            context=f"directive {directive_id!r} effect",
        )
        effect = SuppressNextBoundaryEffect()
    elif kind == "set_next_token_case":
        _require_exact_keys(
            effect_data,
            required={"kind", "value"},
            optional=set(),
            context=f"directive {directive_id!r} effect",
        )
        value = effect_data["value"]
        if not isinstance(value, str) or value not in {
            "capitalized",
            "upper",
            "lower",
        }:
            raise ValueError(
                f"directive {directive_id!r} has unsupported next-token case: {value!r}"
            )
        effect = SetNextTokenCaseEffect(cast(NextTokenCase, value))
    elif kind == "set_next_number_style":
        _require_exact_keys(
            effect_data,
            required={"kind", "value"},
            optional=set(),
            context=f"directive {directive_id!r} effect",
        )
        value = effect_data["value"]
        if value != "digits":
            raise ValueError(f"directive {directive_id!r} has unsupported number style: {value!r}")
        effect = SetNextNumberStyleEffect(cast(NumberStyle, value))
    elif kind == "set_literal_next":
        _require_exact_keys(
            effect_data,
            required={"kind"},
            optional=set(),
            context=f"directive {directive_id!r} effect",
        )
        effect = SetLiteralNextEffect()
    else:
        raise ValueError(f"directive {directive_id!r} has unsupported effect kind: {kind!r}")
    return DirectiveEffectSpec(directive_id, axis, lifetime, effect)


def _validate_effect_contract(
    axis: DirectiveAxis,
    lifetime: DirectiveLifetime,
    effect: DirectiveEffect,
) -> None:
    if isinstance(effect, SetPersistentCapsEffect):
        expected = ("capitalization", "persistent")
    elif isinstance(effect, SuppressNextBoundaryEffect):
        expected = ("spacing", "one_shot")
    elif isinstance(effect, SetNextTokenCaseEffect):
        expected = ("capitalization", "one_shot")
    elif isinstance(effect, SetNextNumberStyleEffect):
        expected = ("numbers", "one_shot")
    else:
        expected = ("literals", "one_shot")
    if (axis, lifetime) != expected:
        raise ValueError(
            f"directive effect {effect.kind!r} requires axis/lifetime "
            f"{expected[0]!r}/{expected[1]!r}"
        )


def _load_homophones(
    raw: object,
    *,
    locale: str,
) -> tuple[DirectiveHomophone, ...]:
    by_locale = _require_mapping(raw, "directive catalog homophones")
    _require_exact_keys(
        by_locale,
        required={locale},
        optional=set(),
        context="directive catalog homophones",
    )
    entries = _require_mapping(
        by_locale[locale],
        f"directive catalog homophones.{locale}",
    )
    if len(entries) > DIRECTIVE_CATALOG_MAX_HOMOPHONES:
        raise ValueError("directive catalog exceeds the reviewed homophone bound")
    homophones: list[DirectiveHomophone] = []
    for observed, canonical in entries.items():
        if not isinstance(observed, str) or not isinstance(canonical, str):
            raise TypeError("directive homophone entries must map string tokens to string tokens")
        homophones.append(DirectiveHomophone(observed, canonical))
    return tuple(sorted(homophones))


def _validate_homophone_contract(
    homophones: tuple[DirectiveHomophone, ...],
    *,
    recognition_specs: tuple[DirectiveSpec, ...],
) -> None:
    observed = tuple(value.observed_token for value in homophones)
    if len(observed) != len(set(observed)):
        raise ValueError("a directive homophone observed token maps to multiple canonicals")
    canonical = frozenset(value.canonical_token for value in homophones)
    overlap = sorted(set(observed).intersection(canonical))
    if overlap:
        raise ValueError(
            "directive homophone mappings must be non-recursive: " + ", ".join(overlap)
        )
    spoken_tokens = {
        token
        for spec in recognition_specs
        for pattern in spec.spoken_patterns
        for token in normalize_utterance(pattern)
    }
    unused = sorted(canonical - spoken_tokens)
    if unused:
        raise ValueError(
            "directive homophone canonical token is unused by spoken forms: " + ", ".join(unused)
        )


def _unique_by_id(
    values: Iterable[Any],
    key: Any,
    description: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for value in values:
        identifier = key(value)
        if identifier in result:
            raise ValueError(f"duplicate {description} id: {identifier!r}")
        result[identifier] = value
    return result


def _require_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise TypeError(f"{context} keys must be strings")
    return cast(Mapping[str, object], value)


def _require_exact_keys(
    value: Mapping[str, object],
    *,
    required: set[str],
    optional: set[str],
    context: str,
) -> None:
    actual = set(value)
    missing = sorted(required - actual)
    unknown = sorted(actual - required - optional)
    if missing:
        raise ValueError(f"{context} is missing key(s): {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{context} has unknown key(s): {', '.join(unknown)}")


__all__ = [
    "DEFAULT_DIRECTIVE_CATALOG_PATH",
    "DIRECTIVE_CATALOG_MAX_DECLARATIONS",
    "DIRECTIVE_CATALOG_MAX_HOMOPHONES",
    "DirectiveCatalog",
    "DirectiveCatalogIdentity",
    "DirectiveCatalogSchemaVersion",
    "DirectiveEffect",
    "DirectiveEffectSpec",
    "SetLiteralNextEffect",
    "SetNextNumberStyleEffect",
    "SetNextTokenCaseEffect",
    "SetPersistentCapsEffect",
    "SuppressNextBoundaryEffect",
    "directive_catalog_from_data",
    "directive_catalog_semantic_digest",
    "load_default_directive_catalog",
    "load_directive_catalog",
    "locate_default_directive_catalog",
]
