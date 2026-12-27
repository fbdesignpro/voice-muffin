# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from collections.abc import Mapping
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
from voice_muffin.insertion.context_view import (
    EndpointFinalContext,
    FinalContextView,
    ObservedFinalContext,
    UnavailableFinalContext,
    final_context_active_window,
    final_context_predicate_view,
)
from voice_muffin.insertion.model import (
    ApplicationTypingChoice,
    ApplicationTypingSource,
    EffectiveInsertionPolicy,
    InsertionPolicyConfiguration,
    InsertionPolicyName,
    InsertionPolicyRule,
    InsertionPolicySource,
    PolicyRuleEvaluation,
)

DEFAULT_INSERTION_POLICY_PATH = Path("config/insertion/context-rules.yaml")
INSERTION_POLICY_MAX_RULES = 64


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
                "insertion-policy mapping keys must be scalar"
            ) from exc
        if duplicate:
            raise ValueError(
                f"duplicate insertion-policy mapping key: {key!r}"
            )
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


class InsertionPolicyResolver:
    """Pure ordered first-match resolver over one final target view."""

    def __init__(self, configuration: InsertionPolicyConfiguration) -> None:
        if not isinstance(configuration, InsertionPolicyConfiguration):
            raise TypeError(
                "insertion policy resolver requires validated configuration"
            )
        self.configuration = configuration

    def resolve(
        self,
        final_context: FinalContextView,
        *,
        configuration_generation: str,
        applications: ApplicationTypingSource,
    ) -> EffectiveInsertionPolicy:
        """Rules first, then the window's application entries, then the default.

        A multi-key rule (markdown in VS Code) is more specific than any
        application entry, so it keeps precedence over the entry's typing.
        """
        if isinstance(final_context, UnavailableFinalContext):
            raise TypeError(
                "cannot resolve insertion policy without required target "
                f"evidence: {final_context.reason}"
            )
        if not isinstance(
            final_context,
            EndpointFinalContext | ObservedFinalContext,
        ):
            raise TypeError("insertion policy final context is invalid")
        if (
            not isinstance(configuration_generation, str)
            or not configuration_generation.strip()
        ):
            raise ValueError(
                "insertion policy configuration_generation must not be empty"
            )
        generation = configuration_generation.strip()
        view = final_context_predicate_view(final_context)
        evaluations: list[PolicyRuleEvaluation] = []
        matched: InsertionPolicyRule | None = None
        for rule in self.configuration.rules:
            result = evaluate_context_predicate(rule.when, view)
            evaluations.append(
                PolicyRuleEvaluation(
                    rule.id,
                    result.matches,
                    result.unavailable_keys,
                    result.mismatched_keys,
                )
            )
            if result.matches:
                matched = rule
                break

        application: ApplicationTypingChoice | None = None
        if matched is None:
            window = final_context_active_window(final_context)
            application = None if window is None else applications.typing_for(window)
        if matched is not None:
            name = matched.use
            source: InsertionPolicySource = view.source
            matched_rule_id = matched.id
            fallback_reason = None
            selection = matched.id
        elif application is not None:
            name = cast(InsertionPolicyName, application.typing)
            source = "application"
            matched_rule_id = None
            fallback_reason = None
            # The entries' typing digest: an edited entry is a new decision.
            selection = (
                f"application:{application.application_id}:{name}:"
                f"{applications.typing_digest}"
            )
        else:
            name = self.configuration.default
            source = "configured_default"
            matched_rule_id = None
            unavailable = tuple(
                sorted(
                    {
                        key
                        for result in evaluations
                        for key in result.unavailable_keys
                    }
                )
            )
            fallback_reason = (
                "predicate_inputs_unavailable:" + ",".join(unavailable)
                if unavailable
                else "no_rule_matched"
            )
            selection = f"default:{name}"
        identity = final_context.identity
        evidence_id = final_context.target.evidence_id
        return EffectiveInsertionPolicy(
            resolution_id=_resolution_id(
                identity.program_id,
                evidence_id,
                generation,
                self.configuration.semantic_digest,
                selection,
            ),
            identity=identity,
            final_target_evidence_id=evidence_id,
            configuration_generation=generation,
            name=name,
            source=source,
            configured_default=self.configuration.default,
            matched_rule_id=matched_rule_id,
            used_observation=isinstance(
                final_context,
                ObservedFinalContext,
            ),
            fallback_reason=fallback_reason,
            evaluations=tuple(evaluations),
            matched_application_id=None if application is None else application.application_id,
            matched_application_label="" if application is None else application.label,
        )


def load_insertion_policy(
    path: str | Path,
) -> InsertionPolicyConfiguration:
    policy_path = Path(path)
    try:
        with policy_path.open("r", encoding="utf-8") as handle:
            raw = yaml.load(handle, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid insertion-policy YAML: {exc}") from exc
    return insertion_policy_from_data(raw)


def load_default_insertion_policy() -> InsertionPolicyConfiguration:
    return load_insertion_policy(locate_default_insertion_policy())


def locate_default_insertion_policy() -> Path:
    if DEFAULT_INSERTION_POLICY_PATH.is_file():
        return DEFAULT_INSERTION_POLICY_PATH
    source_tree_path = (
        Path(__file__).resolve().parents[3]
        / DEFAULT_INSERTION_POLICY_PATH
    )
    if source_tree_path.is_file():
        return source_tree_path
    installed = _locate_installed_policy()
    if installed is not None:
        return installed
    raise FileNotFoundError(
        "Default insertion policy not found in source or installed data: "
        f"{DEFAULT_INSERTION_POLICY_PATH}"
    )


def insertion_policy_from_data(
    raw: object,
) -> InsertionPolicyConfiguration:
    root = _require_mapping(raw, "insertion policy")
    _require_exact_keys(
        root,
        required={"schema_version", "default", "rules"},
        optional=set(),
        context="insertion policy",
    )
    if root["schema_version"] != 1 or type(root["schema_version"]) is not int:
        raise ValueError("insertion-policy schema_version must be 1")
    default = _policy_name(root["default"], "insertion-policy default")
    rules_raw = root["rules"]
    if not isinstance(rules_raw, list):
        raise TypeError("insertion-policy rules must be an ordered list")
    if len(rules_raw) > INSERTION_POLICY_MAX_RULES:
        raise ValueError(
            "insertion-policy rules exceed the reviewed 64-rule bound"
        )
    rules: list[InsertionPolicyRule] = []
    for index, value in enumerate(rules_raw):
        rule = _require_mapping(
            value,
            f"insertion-policy rule {index}",
        )
        _require_exact_keys(
            rule,
            required={"id", "when", "use"},
            optional=set(),
            context=f"insertion-policy rule {index}",
        )
        predicate = _predicate_from_data(
            rule["when"],
            context=f"insertion-policy rule {index} when",
        )
        rule_id = rule["id"]
        if not isinstance(rule_id, str):
            raise TypeError(
                f"insertion-policy rule {index} id must be a string"
            )
        rules.append(
            InsertionPolicyRule(
                rule_id,
                predicate,
                _policy_name(
                    rule["use"],
                    f"insertion-policy rule {index} use",
                ),
            )
        )
    ids = tuple(rule.id for rule in rules)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate insertion-policy rule id")
    digest = _semantic_digest(default, tuple(rules))
    return InsertionPolicyConfiguration(
        1,
        default,
        tuple(rules),
        digest,
    )


def _predicate_from_data(
    raw: object,
    *,
    context: str,
) -> ContextPredicate:
    values = _require_mapping(raw, context)
    unknown = set(values) - PREDICATE_KEYS
    if unknown:
        raise ValueError(
            f"{context} contains unknown predicate keys: "
            + ", ".join(sorted(str(value) for value in unknown))
        )
    if not values:
        raise ValueError(f"{context} must not be empty")
    if not all(isinstance(key, str) for key in values):
        raise TypeError(f"{context} keys must be strings")
    return ContextPredicate(**cast(dict[str, Any], values))


def _policy_name(raw: object, context: str) -> InsertionPolicyName:
    if not isinstance(raw, str):
        raise TypeError(f"{context} must be a string")
    normalized = raw.strip().casefold()
    if normalized not in {"smart", "exact"}:
        raise ValueError(f"{context} must be smart or exact")
    return cast(InsertionPolicyName, normalized)


def _semantic_digest(
    default: InsertionPolicyName,
    rules: tuple[InsertionPolicyRule, ...],
) -> str:
    canonical = {
        "schema_version": 1,
        "default": default,
        "rules": [
            {
                "id": rule.id,
                "when": {
                    key: getattr(rule.when, key)
                    for key in sorted(rule.when.configured_keys)
                },
                "use": rule.use,
            }
            for rule in rules
        ],
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return sha256(
        b"voice-muffin.insertion-policy.v1\0" + encoded
    ).hexdigest()


def _resolution_id(
    program_id: str,
    evidence_id: str,
    generation: str,
    configuration_digest: str,
    selection: str,
) -> str:
    material = (
        f"{program_id}\0{evidence_id}\0{generation}\0"
        f"{configuration_digest}\0{selection}"
    ).encode()
    digest = sha256(
        b"voice-muffin.m17.policy-resolution\0" + material
    ).hexdigest()
    return f"policy:{digest[:32]}"


def _locate_installed_policy() -> Path | None:
    try:
        installed_distribution = distribution("voice-muffin")
    except PackageNotFoundError:
        return None
    direct = Path(
        str(
            installed_distribution.locate_file(
                DEFAULT_INSERTION_POLICY_PATH.as_posix()
            )
        )
    )
    if direct.is_file():
        return direct
    expected = DEFAULT_INSERTION_POLICY_PATH.parts
    for installed_file in installed_distribution.files or ():
        if installed_file.parts[-len(expected) :] != expected:
            continue
        path = Path(
            str(installed_distribution.locate_file(installed_file))
        )
        if path.is_file():
            return path
    return None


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


__all__ = [
    "DEFAULT_INSERTION_POLICY_PATH",
    "INSERTION_POLICY_MAX_RULES",
    "InsertionPolicyResolver",
    "insertion_policy_from_data",
    "load_default_insertion_policy",
    "load_insertion_policy",
    "locate_default_insertion_policy",
]
