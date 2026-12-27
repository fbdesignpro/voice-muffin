# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from voice_muffin.commands.model import ProgramExecutionIdentity
from voice_muffin.context.app_rules import ContextPredicate, PredicateKey
from voice_muffin.context.model import WindowInfo

InsertionPolicyName: TypeAlias = Literal["smart", "exact"]
InsertionPolicySource: TypeAlias = Literal[
    "endpoint",
    "execution_observation",
    "application",
    "configured_default",
]


class ApplicationTypingChoice(Protocol):
    """One application entry's typing preference for a window."""

    @property
    def application_id(self) -> str: ...

    @property
    def label(self) -> str: ...

    @property
    def typing(self) -> str: ...


class ApplicationTypingSource(Protocol):
    """Where application entries' typing comes from; kept apart from `applications`."""

    @property
    def typing_digest(self) -> str: ...

    def typing_for(self, window: WindowInfo) -> ApplicationTypingChoice | None: ...


class _NoApplicationTyping:
    typing_digest = ""

    def typing_for(self, window: WindowInfo) -> ApplicationTypingChoice | None:
        return None


# No application entries: rules, then the configured default.
NO_APPLICATION_TYPING: ApplicationTypingSource = _NoApplicationTyping()

_STABLE_ID_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_STABLE_ID_MAX_CHARS = 64


@dataclass(frozen=True)
class InsertionPolicyRule:
    id: str
    when: ContextPredicate
    use: InsertionPolicyName

    def __post_init__(self) -> None:
        if (
            not isinstance(self.id, str)
            or len(self.id) > _STABLE_ID_MAX_CHARS
            or not _STABLE_ID_RE.fullmatch(self.id)
        ):
            raise ValueError("insertion-policy rule id must be stable and nonempty")
        if not isinstance(self.when, ContextPredicate):
            raise TypeError("insertion-policy rule predicate is invalid")
        if not self.when.configured_keys:
            raise ValueError("insertion-policy rules cannot use an empty predicate")
        if self.use not in {"smart", "exact"}:
            raise ValueError(f"unsupported insertion policy: {self.use!r}")


@dataclass(frozen=True)
class InsertionPolicyConfiguration:
    schema_version: Literal[1]
    default: InsertionPolicyName
    rules: tuple[InsertionPolicyRule, ...]
    semantic_digest: str

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(
                "insertion-policy configuration schema_version must be 1"
            )
        if self.default not in {"smart", "exact"}:
            raise ValueError(
                f"unsupported configured insertion policy: {self.default!r}"
            )
        if not isinstance(self.rules, tuple) or not all(
            isinstance(rule, InsertionPolicyRule) for rule in self.rules
        ):
            raise TypeError("insertion-policy rules must be an immutable tuple")
        ids = tuple(rule.id for rule in self.rules)
        if len(ids) != len(set(ids)):
            raise ValueError("insertion-policy rule ids must be unique")
        if not isinstance(self.semantic_digest, str) or not _SHA256_RE.fullmatch(
            self.semantic_digest
        ):
            raise ValueError(
                "insertion-policy semantic digest must be a lowercase SHA-256"
            )


@dataclass(frozen=True)
class PolicyRuleEvaluation:
    rule_id: str
    matched: bool
    unavailable_keys: tuple[PredicateKey, ...] = ()
    mismatched_keys: tuple[PredicateKey, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id:
            raise ValueError("policy evaluation rule_id must not be empty")
        if self.matched and (self.unavailable_keys or self.mismatched_keys):
            raise ValueError("a matching rule cannot report failed predicate keys")


@dataclass(frozen=True)
class EffectiveInsertionPolicy:
    resolution_id: str
    identity: ProgramExecutionIdentity
    final_target_evidence_id: str
    configuration_generation: str
    name: InsertionPolicyName
    source: InsertionPolicySource
    configured_default: InsertionPolicyName
    matched_rule_id: str | None = None
    used_observation: bool = False
    fallback_reason: str | None = None
    evaluations: tuple[PolicyRuleEvaluation, ...] = ()
    # Set when an application entry decided, after no rule matched.
    matched_application_id: str | None = None
    matched_application_label: str = ""

    def __post_init__(self) -> None:
        for name in (
            "resolution_id",
            "final_target_evidence_id",
            "configuration_generation",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"effective insertion policy {name} must not be empty")
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError(
                "effective insertion policy identity must be a "
                "ProgramExecutionIdentity"
            )
        if self.name not in {"smart", "exact"}:
            raise ValueError(f"unsupported effective insertion policy: {self.name!r}")
        if self.configured_default not in {"smart", "exact"}:
            raise ValueError("configured default insertion policy is invalid")
        if self.source not in {
            "endpoint",
            "execution_observation",
            "application",
            "configured_default",
        }:
            raise ValueError(
                f"unsupported insertion policy source: {self.source!r}"
            )
        if type(self.used_observation) is not bool:
            raise TypeError("used_observation must be a boolean")
        if (self.source == "application") != (self.matched_application_id is not None):
            raise ValueError(
                "application provenance needs exactly the deciding application"
            )
        if self.source == "application":
            if self.matched_rule_id is not None or self.fallback_reason is not None:
                raise ValueError(
                    "an application decision follows only when no rule matched"
                )
        elif self.matched_rule_id is None:
            if self.source != "configured_default":
                raise ValueError(
                    "an unmatched policy must use configured-default provenance"
                )
            if self.fallback_reason is None:
                raise ValueError(
                    "configured-default policy use requires a fallback reason"
                )
        elif self.source == "configured_default":
            raise ValueError(
                "a matched policy rule cannot use configured-default provenance"
            )
        if not isinstance(self.evaluations, tuple) or not all(
            isinstance(value, PolicyRuleEvaluation)
            for value in self.evaluations
        ):
            raise TypeError("policy evaluations must be an immutable tuple")

    @property
    def allows_boundary_inference(self) -> bool:
        return self.name == "smart"

    @property
    def allows_automatic_sentence_capitalization(self) -> bool:
        return self.name == "smart"

    @property
    def preserves_intrinsic_payload_characters(self) -> Literal[True]:
        return True


__all__ = [
    "NO_APPLICATION_TYPING",
    "ApplicationTypingChoice",
    "ApplicationTypingSource",
    "EffectiveInsertionPolicy",
    "InsertionPolicyConfiguration",
    "InsertionPolicyName",
    "InsertionPolicyRule",
    "InsertionPolicySource",
    "PolicyRuleEvaluation",
]
