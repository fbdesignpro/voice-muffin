# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pure insertion-policy, final-context, and M18 adjacent-text contracts."""

from voice_muffin.insertion.context_view import (
    EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS,
    AdjacentContextSource,
    EffectiveInsertionContext,
    EffectiveInsertionContextSource,
    EndpointFinalContext,
    FinalContextView,
    FinalTargetEvidence,
    FinalTargetReliability,
    FinalTargetSource,
    ObservedFinalContext,
    UnavailableFinalContext,
    build_final_context,
    derive_effective_insertion_context,
    final_context_predicate_view,
)
from voice_muffin.insertion.model import (
    EffectiveInsertionPolicy,
    InsertionPolicyConfiguration,
    InsertionPolicyName,
    InsertionPolicyRule,
    InsertionPolicySource,
    PolicyRuleEvaluation,
)
from voice_muffin.insertion.policy import (
    DEFAULT_INSERTION_POLICY_PATH,
    InsertionPolicyResolver,
    insertion_policy_from_data,
    load_default_insertion_policy,
    load_insertion_policy,
    locate_default_insertion_policy,
)
from voice_muffin.insertion.requirements import (
    observation_request_for_program,
    predicate_observation_fields,
)

__all__ = [
    "DEFAULT_INSERTION_POLICY_PATH",
    "EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS",
    "AdjacentContextSource",
    "EffectiveInsertionContext",
    "EffectiveInsertionContextSource",
    "EffectiveInsertionPolicy",
    "EndpointFinalContext",
    "FinalContextView",
    "FinalTargetEvidence",
    "FinalTargetReliability",
    "FinalTargetSource",
    "InsertionPolicyConfiguration",
    "InsertionPolicyName",
    "InsertionPolicyResolver",
    "InsertionPolicyRule",
    "InsertionPolicySource",
    "ObservedFinalContext",
    "PolicyRuleEvaluation",
    "UnavailableFinalContext",
    "build_final_context",
    "derive_effective_insertion_context",
    "final_context_predicate_view",
    "insertion_policy_from_data",
    "load_default_insertion_policy",
    "load_insertion_policy",
    "locate_default_insertion_policy",
    "observation_request_for_program",
    "predicate_observation_fields",
]
