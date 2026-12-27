# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""One projection of render decisions for every developer-tool surface.

Both diagnostic surfaces publish the same fields for the same decision: the
command runner prints these mappings with ``repr`` (so spans read as tuples)
and the render inspector encodes them as JSON (so the same spans read as
arrays). Keeping one projection here prevents the two from drifting apart.

Spans are labelled by their coordinate space. ``token_span`` and
``character_span`` stay in recognition source coordinates; every ``rendered``
span, and a replacement's ``character_span``, are final-intrinsic.
"""

from __future__ import annotations

from collections.abc import Sequence

from voice_muffin.transcription.model import (
    LexiconRenderDecision,
    ReplacementRenderDecision,
)
from voice_muffin.transcription.numbers import NumberRenderDecision


def number_decision_evidence(
    decisions: Sequence[NumberRenderDecision],
) -> list[dict[str, object]]:
    return [
        {
            "source": decision.source,
            "kind": decision.kind,
            "outcome": decision.outcome,
            "reason": decision.reason,
            "text": decision.text,
            "output": decision.rendered,
            "token_span": (decision.token_start, decision.token_end),
            "character_span": (
                decision.character_start,
                decision.character_end,
            ),
            "rendered_span": (
                None
                if decision.rendered_character_start is None
                else (
                    decision.rendered_character_start,
                    decision.rendered_character_end,
                )
            ),
            "repairs": [
                {
                    "token_index": repair.token_index,
                    "observed": repair.observed_token,
                    "canonical": repair.canonical_token,
                }
                for repair in decision.repairs
            ],
        }
        for decision in decisions
    ]


def replacement_decision_evidence(
    decisions: Sequence[ReplacementRenderDecision],
) -> list[dict[str, object]]:
    return [
        {
            "entry_id": decision.entry_id,
            "layer": decision.layer,
            "form": decision.form,
            "matched": decision.matched_text,
            "written": decision.written_text,
            "capitalization": decision.capitalization,
            "join_left": decision.join_left,
            "join_right": decision.join_right,
            "outcome": decision.outcome,
            "rendered": decision.rendered_text,
            "character_span": (
                decision.character_start,
                decision.character_end,
            ),
        }
        for decision in decisions
    ]


def lexicon_decision_evidence(
    decisions: Sequence[LexiconRenderDecision],
) -> list[dict[str, object]]:
    """Every lexicon candidate the render saw, with what it decided.

    `heard` is recognition text in source coordinates and `expected_visible`
    the exact final text the decision occupies; they are separate on purpose.
    The winning pronunciation is named in full, because an entry with several
    pronunciations is not identified by its id and written text alone.
    """

    return [
        {
            "entry_source": decision.entry_source,
            "entry_id": decision.entry_id,
            "learned_id": decision.learned_id,
            "heard": decision.heard,
            "heard_phones": " ".join(decision.heard_phones),
            "written": decision.written,
            "matched_spelling": decision.matched_spelling,
            "matched_source": decision.matched_source,
            "matched_phones": " ".join(decision.matched_phones),
            "p": round(decision.p, 6),
            "components": {
                "similarity": round(decision.components.similarity, 6),
                "prior": round(decision.components.prior, 6),
                "context": round(decision.components.context, 6),
                "boost": round(decision.components.boost, 6),
                "common_word_penalty": round(
                    decision.components.common_word_penalty, 6
                ),
                "z": round(decision.components.z, 6),
            },
            "score": round(decision.score, 6),
            "matcher_disposition": decision.candidate.disposition,
            "disposition": decision.disposition,
            "vetoed_by": decision.vetoed_by,
            "no_op": decision.no_op,
            "capitalization": decision.capitalization,
            "join_left": decision.join_left,
            "join_right": decision.join_right,
            "segment_index": decision.segment_index,
            "character_span": decision.source_span,
            "stage_input": decision.stage_input_text,
            "rendered_span": decision.final_span,
            "expected_visible": decision.expected_visible,
            "decision_id": decision.decision_id,
        }
        for decision in decisions
    ]


__all__ = [
    "lexicon_decision_evidence",
    "number_decision_evidence",
    "replacement_decision_evidence",
]
