# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""How the mixed-text consumers obtain lexicon proposals (M128 detail 2).

Shared by the live and recording consumers and the developer tools, so equal
insertion contexts always yield equal scoring contexts and both consumers make
identical decisions. No new capture is performed: the scoring text is exactly
the effective insertion context the consumer already derived, including left
text inferred by dictation continuity from preceding utterances, which the
insertion context caps at 256 characters.
"""

from __future__ import annotations

from collections.abc import Sequence

from voice_muffin.insertion.context_view import EffectiveInsertionContext
from voice_muffin.lexicon.model import LexiconSnapshot
from voice_muffin.lexicon.proposal import LexiconProposal, skipped_proposal
from voice_muffin.lexicon.proposal_worker import LexiconProposalWorker
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.runtime import timing_ledger
from voice_muffin.transcription.model import TextPlan


def scoring_context_for(context: EffectiveInsertionContext) -> LexiconScoringContext:
    """Derive the immutable scoring context from one effective insertion context."""

    if not context.left_text and not context.right_text:
        # "No context" must carry no text, so the context term uses `near` only.
        return LexiconScoringContext()
    return LexiconScoringContext.bounded(
        context.left_text,
        context.right_text,
        "continuity"
        if context.left_context_source == "dictation_continuity"
        else "captured",
    )


def lexicon_proposals(
    worker: LexiconProposalWorker | None,
    plan: TextPlan,
    snapshot: LexiconSnapshot | None,
    contexts: Sequence[LexiconScoringContext],
) -> tuple[LexiconProposal, ...]:
    """One proposal per context through the worker, bounded by its deadline.

    Without a worker or a store the pass is skipped as `disabled`, so every
    render still records why no phonetic decision was made.
    """

    # A running transaction's timing ledger charges this bounded wait to the
    # vocabulary/learning share; with no active ledger the span is a no-op.
    with timing_ledger.span("lexicon_wait"):
        if worker is None or snapshot is None:
            return tuple(
                skipped_proposal(
                    "disabled",
                    proposal_id=f"lexicon:{plan.identity.utterance_id}:unavailable",
                    intrinsic_text=plan.intrinsic_text,
                    scoring_context=context,
                    lexicon_generation="" if snapshot is None else snapshot.generation.value,
                    detail="no lexicon store" if snapshot is None else "no lexicon worker",
                )
                for context in contexts
            )
        return worker.submit(plan, snapshot, contexts)


__all__ = ["lexicon_proposals", "scoring_context_for"]
