# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json

from tests.test_command_session_m19 import _process
from tests.test_inspect_rendering import run_inspection
from voice_muffin.devtools.render_evidence import (
    number_decision_evidence,
    replacement_decision_evidence,
)
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.runtime.events import MixedTextConsumed
from voice_muffin.transcription.model import ReplacementRenderDecision
from voice_muffin.transcription.numbers import NumberRenderDecision

NUMBER = NumberRenderDecision(
    source="automatic",
    kind="cardinal",
    outcome="converted",
    reason=None,
    text="twenty five",
    rendered="25",
    token_start=0,
    token_end=2,
    character_start=0,
    character_end=11,
    rendered_character_start=0,
    rendered_character_end=2,
)
REPLACEMENT = ReplacementRenderDecision(
    entry_id="three_d",
    form="three d",
    matched_text="three d",
    written_text="3D",
    capitalization="literal",
    join_left="policy",
    join_right="policy",
    outcome="substituted",
    rendered_text="3D",
    character_start=4,
    character_end=6,
)


def test_one_projection_serves_both_developer_tool_surfaces() -> None:
    # The command runner prints these mappings with repr, so spans read as
    # tuples; the render inspector encodes the same mappings as JSON, so the
    # same spans read as arrays. Pinning both shapes keeps them in step.
    number = number_decision_evidence((NUMBER,))
    replacement = replacement_decision_evidence((REPLACEMENT,))

    assert repr(number) == (
        "[{'source': 'automatic', 'kind': 'cardinal', 'outcome': 'converted', "
        "'reason': None, 'text': 'twenty five', 'output': '25', "
        "'token_span': (0, 2), 'character_span': (0, 11), "
        "'rendered_span': (0, 2), 'repairs': []}]"
    )
    assert json.loads(json.dumps(number)) == [
        {
            "source": "automatic",
            "kind": "cardinal",
            "outcome": "converted",
            "reason": None,
            "text": "twenty five",
            "output": "25",
            "token_span": [0, 2],
            "character_span": [0, 11],
            "rendered_span": [0, 2],
            "repairs": [],
        }
    ]
    assert repr(replacement) == (
        "[{'entry_id': 'three_d', 'layer': 'shipped', 'form': 'three d', "
        "'matched': 'three d', 'written': '3D', 'capitalization': 'literal', "
        "'join_left': 'policy', 'join_right': 'policy', "
        "'outcome': 'substituted', 'rendered': '3D', "
        "'character_span': (4, 6)}]"
    )


def test_a_rejected_number_serializes_an_absent_rendered_span() -> None:
    rejected = NumberRenderDecision(
        source="numeral",
        kind="malformed",
        outcome="rejected",
        reason="mixed_words_digits",
        text="twenty 5",
        rendered=None,
        token_start=0,
        token_end=2,
        character_start=0,
        character_end=8,
    )

    assert number_decision_evidence((rejected,))[0]["rendered_span"] is None


def test_run_commands_prints_exact_replacement_evidence() -> None:
    _, events, _, _ = _process("three d period", diagnostic=True)
    consumed = next(
        event for event in events if isinstance(event, MixedTextConsumed)
    )
    output = _format_event(consumed)

    assert "replacement_decisions=[{'entry_id': 'three_d'" in output
    assert "'matched': 'three d'" in output
    assert "'written': '3D'" in output
    assert "'rendered': '3D'" in output
    assert "'outcome': 'substituted'" in output
    # Beside the number decisions, and the ordered literal targets in place of
    # the removed scalar.
    assert "number_decisions=[" in output
    assert output.index("number_decisions=") < output.index(
        "replacement_decisions="
    )
    assert "literal_targets=- " in output


def test_run_commands_prints_ordered_literal_targets() -> None:
    _, events, _, _ = _process("literal three d", diagnostic=True)
    consumed = next(
        event for event in events if isinstance(event, MixedTextConsumed)
    )
    output = _format_event(consumed)

    assert "literal_targets=['number', 'hard_replacement']" in output
    assert "'outcome': 'vetoed_by_literal'" in output


def test_inspect_rendering_publishes_exact_replacement_evidence() -> None:
    result = json.loads(
        run_inspection(
            "m18-smart-context.json",
            "--payload",
            "three d period",
            "--show-text",
        ).stdout
    )
    render = result["render"]

    assert render["replacement_decisions"] == [
        {
            "entry_id": "three_d",
            "layer": "shipped",
            "form": "three d",
            "matched": "three d",
            "written": "3D",
            "capitalization": "literal",
            "join_left": "policy",
            "join_right": "policy",
            "outcome": "substituted",
            "rendered": "3D",
            "character_span": [0, 2],
        }
    ]
    assert render["number_decisions"][0]["character_span"] == [0, 5]
    assert render["number_decisions"][0]["rendered_span"] == [0, 2]
    replacement_transform = next(
        value
        for value in render["applied_transforms"]
        if value["transform"] == "hard_replacement"
    )
    assert replacement_transform["character_index"] == 0
    assert replacement_transform["target_kind"] == "hard_replacement"
