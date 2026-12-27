# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import io
from pathlib import Path

import pytest
from rich.console import Console

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import (
    Chord,
    CommandSpec,
    KeyStep,
    ResolvedWindowTarget,
    SlotSpec,
    TokenSpan,
)
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.devtools.command_repl import _print_matches
from voice_muffin.devtools.export_vosk_grammar import grammar_word_sources
from voice_muffin.recognition.arbitration import Phase3CandidateArbitrator
from voice_muffin.recognition.model import CandidateTiming, RecognitionCandidate, TimedWord

PACKS_DIR = Path("config/commands")


@pytest.fixture(scope="module")
def resolver() -> CommandResolver:
    loaded = load_command_packs(PACKS_DIR)
    assert not loaded.has_errors
    return CommandResolver(
        loaded.specs,
        capabilities=CapabilityReport(
            can_list_windows=True,
            can_activate_window=True,
        ),
    )


@pytest.mark.parametrize(
    ("text", "command_id", "value", "repair_count"),
    [
        ("right for", "core.navigation.right", 4, 1),
        ("right ate", "core.navigation.right", 8, 1),
        ("delete tree lines", "core.editing.delete_lines", 3, 1),
        ("up twenty for", "core.navigation.up", 24, 1),
        ("switch to", "core.navigation.switch", 2, 1),
        ("switch two", "core.navigation.switch", 2, 0),
        ("switch for", "core.navigation.switch", 4, 1),
        ("go to four", "core.navigation.go_to_line", 4, 0),
        ("go to for", "core.navigation.go_to_line", 4, 1),
    ],
)
def test_shipped_integer_commands_resolve_canonical_and_repaired_forms(
    resolver: CommandResolver,
    text: str,
    command_id: str,
    value: int,
    repair_count: int,
) -> None:
    resolution = resolver.resolve(text, "utt", ContextSnapshot(snapshot_id="ctx"))

    assert resolution.plan is not None
    assert resolution.matches[0].command_id == command_id
    assert resolution.matches[0].slot_values["n"] == value
    assert resolution.matches[0].repair_cost == repair_count


def test_window_switch_collision_uses_only_complete_declared_patterns(
    resolver: CommandResolver,
) -> None:
    snapshot = window_snapshot("notepad", "seven")

    literal = resolver.resolve("switch to notepad", "utt", snapshot)
    alias = resolver.resolve("switch two notepad", "utt", snapshot)
    numeric = resolver.resolve("switch two", "utt", snapshot)
    numeric_repaired = resolver.resolve("switch to", "utt", snapshot)
    number_named_window = resolver.resolve("switch to seven", "utt", snapshot)

    for resolution in (literal, alias, number_named_window):
        assert resolution.plan is not None
        assert resolution.matches[0].command_id == "window.switch_to"
        assert resolution.matches[0].repair_cost == 0
        assert isinstance(resolution.matches[0].slot_values["target"], ResolvedWindowTarget)

    assert numeric.matches[0].command_id == "core.navigation.switch"
    assert numeric.matches[0].repair_cost == 0
    assert numeric_repaired.matches[0].command_id == "core.navigation.switch"
    assert numeric_repaired.matches[0].repair_cost == 1


def test_missing_window_target_does_not_fall_through_to_numeric_switch(
    resolver: CommandResolver,
) -> None:
    resolution = resolver.resolve(
        "switch to definitely missing",
        "utt",
        window_snapshot("notepad"),
    )

    assert resolution.plan is None
    assert resolution.lexical_match
    assert resolution.matches[0].command_id == "window.switch_to"
    assert resolution.matches[0].repair_cost == 0
    assert all(match.command_id != "core.navigation.switch" for match in resolution.matches)


def test_go_to_window_alias_is_removed_without_affecting_line_navigation(
    resolver: CommandResolver,
) -> None:
    snapshot = window_snapshot("notepad")

    assert resolver.resolve("go to notepad", "utt", snapshot).matches == ()
    assert resolver.resolve("go to four", "utt", snapshot).matches[0].command_id == (
        "core.navigation.go_to_line"
    )
    assert resolver.resolve("go to for", "utt", snapshot).matches[0].slot_values == {
        "n": 4
    }


@pytest.mark.parametrize(
    "text",
    ["up to now we continue", "right for the job", "look at the tree", "gap to"],
)
def test_repaired_command_prefixes_and_numeric_looking_literals_do_not_match(
    resolver: CommandResolver,
    text: str,
) -> None:
    assert resolver.resolve(text, "utt", ContextSnapshot(snapshot_id="ctx")).matches == ()


def test_repaired_prefix_with_suffix_remains_one_unchanged_plain_payload(
    resolver: CommandResolver,
) -> None:
    raw = candidate("general", "up to now we continue")

    resolution = resolver.resolve_program(
        raw,
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert resolution.program is not None
    assert resolution.program.form == "plain_payload"
    assert not resolution.program.has_controls
    assert resolution.program.normalized_tokens == ("up", "to", "now", "we", "continue")
    assert resolution.program.payload is not None
    assert resolution.program.payload.fallback_text == "up to now we continue"


def test_program_repairs_preserve_raw_tokens_timing_spans_and_equivalence(
    resolver: CommandResolver,
) -> None:
    snapshot = ContextSnapshot(snapshot_id="ctx", utterance_id="utt")
    repaired_candidate = timed_candidate("right for down tree")
    canonical_candidate = timed_candidate("right four down three")

    repaired = resolver.resolve_program(repaired_candidate, "utt", snapshot)
    canonical = resolver.resolve_program(canonical_candidate, "utt", snapshot)

    assert repaired.program is not None
    assert canonical.program is not None
    program = repaired.program
    assert program.normalized_tokens == ("right", "for", "down", "tree")
    assert program.candidate_timing is repaired_candidate.timing
    assert [step.repairs[0].token_span for step in program.closed_commands] == [
        TokenSpan(1, 2),
        TokenSpan(3, 4),
    ]
    assert program.equivalence_key() == canonical.program.equivalence_key()


def test_open_tail_program_copies_typed_prefix_repairs_without_moving_payload() -> None:
    command = CommandSpec(
        id="repeat.say",
        spoken_patterns=("repeat <n> say <text>",),
        slots={
            "n": SlotSpec("n", "integer", min=1, max=99),
            "text": SlotSpec("text", "dictation"),
        },
        steps=(KeyStep(Chord("space"), repeat_expr="{n}"),),
        auto_release=False,
    )
    raw = candidate("general", "repeat to say hello world")

    resolution = CommandResolver((command,)).resolve_program(
        raw,
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert resolution.program is not None
    program = resolution.program
    assert program.open_tail_command is not None
    assert program.open_tail_command.repairs[0].token_span == TokenSpan(1, 2)
    assert program.open_tail_command.repairs[0].observed_tokens == ("to",)
    assert program.open_tail_command.token_span == TokenSpan(0, 3)
    assert program.payload is not None
    assert program.payload.token_span == TokenSpan(3, 5)
    assert program.payload.fallback_text == "hello world"


def test_equivalent_canonical_and_repaired_sources_deduplicate_with_selected_provenance(
    resolver: CommandResolver,
) -> None:
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "right four down three"),
            candidate("command_bias", "right for down tree"),
        ),
        resolver,
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert result.status == "selected"
    assert result.selected_source == "command_bias"
    assert result.deduplicated
    assert result.selected is not None
    assert result.selected.program is not None
    assert [step.action_plan.ops for step in result.selected.program.closed_commands]
    assert [step.repairs[0].observed_tokens for step in result.selected.program.closed_commands] == [
        ("for",),
        ("tree",),
    ]


def test_equivalent_exact_plans_ignore_repair_metadata_but_report_selected_source(
    resolver: CommandResolver,
) -> None:
    result = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "right four"),
            candidate("command_bias", "right for"),
        ),
        resolver,
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert result.status == "selected"
    assert result.reason == "equivalent_plans_deduplicated"
    assert result.selected_source == "command_bias"
    assert result.deduplicated
    assert result.selected is not None
    assert result.selected.resolution.matches[0].repairs[0].observed_tokens == ("for",)


def test_command_repl_match_table_shows_selected_repair_provenance(
    resolver: CommandResolver,
) -> None:
    resolution = resolver.resolve(
        "switch to",
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )
    output = io.StringIO()

    _print_matches(Console(file=output, width=240), resolution.matches)

    rendered = output.getvalue()
    assert "Repair Cost" in rendered
    assert "slot=n" in rendered
    assert "tokens=1:2" in rendered
    assert "repair=to->two" in rendered
    assert "value=2" in rendered


def test_shipped_grammar_provenance_reflects_only_declared_window_patterns() -> None:
    loaded = load_command_packs(PACKS_DIR)
    assert not loaded.has_errors

    sources = grammar_word_sources(loaded.specs)

    assert "window.switch_to" in sources["to"]
    assert "window.switch_to" in sources["two"]
    assert "window.switch_to" not in sources["go"]
    assert all(
        "homophone" not in source
        for word_sources in sources.values()
        for source in word_sources
    )


def window_snapshot(*names: str) -> ContextSnapshot:
    windows = tuple(
        WindowInfo(
            ref=WindowRef("fake", str(index)),
            app_name=name,
            title=name,
            is_active=index == len(names) - 1,
            is_visible=True,
            z_order=index,
        )
        for index, name in enumerate(names)
    )
    return ContextSnapshot(
        snapshot_id="ctx",
        windows=WindowCatalog(active_window=windows[-1].ref, windows=windows),
        capabilities=CapabilityReport(
            can_list_windows=True,
            can_activate_window=True,
        ),
    )


def candidate(source: str, text: str) -> RecognitionCandidate:
    return RecognitionCandidate(
        source=source,  # type: ignore[arg-type]
        text=text,
        tokens=tuple(text.split()),
        utterance_id="utt",
    )


def timed_candidate(text: str) -> RecognitionCandidate:
    tokens = tuple(text.split())
    words = tuple(
        TimedWord(token, token, SampleSpan(index * 100, (index + 1) * 100))
        for index, token in enumerate(tokens)
    )
    return RecognitionCandidate(
        source="general",
        text=text,
        tokens=tokens,
        candidate_id="utt:general:timed",
        utterance_id="utt",
        timing=CandidateTiming("utt", "general", 16000, words, True),
    )
