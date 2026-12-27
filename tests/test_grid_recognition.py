# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import time
from dataclasses import replace

import pytest

from tests.test_recognition_multisource import (
    FakeAdapter,
    require_outcome,
    speech_end,
    speech_frame,
    speech_start,
)
from voice_muffin.commands.loader import load_command_packs, load_pack_file
from voice_muffin.core.config import GridConfig, load_config
from voice_muffin.core.show_numbers import show_target_numbers
from voice_muffin.devtools.probe_grid_recognition import PHRASES, evaluate_take
from voice_muffin.recognition.grid import (
    GridCodeParser,
    parse_grid_direction,
    resolve_grid_utterance,
)
from voice_muffin.recognition.model import AdapterFinalResult, RecognizerProfile
from voice_muffin.recognition.overlay_controls import (
    mode_control_phrases,
    overlay_control_phrases,
    overlay_grammar_words,
)
from voice_muffin.recognition.show_numbers import build_show_number_grammar
from voice_muffin.recognition.streaming import (
    ModeAwareStreamingRecognitionManager,
    StreamingRecognitionManager,
)
from voice_muffin.runtime.bootstrap import _make_recognition_manager


@pytest.mark.parametrize("mode,sources", [
    ("normal", ("general",)), ("grid_transient", ("grid_label",)),
    ("show_transient", ("show_number",)),
    ("grid_sticky", ("grid_label",)), ("show_sticky", ("show_number",)),
])
def test_only_the_active_overlay_lane_receives_audio(mode, sources):
    adapters = {source: FakeAdapter(AdapterFinalResult("success", text="c one two"))
                for source in ("general", "show_number", "grid_label")}
    lanes = tuple(StreamingRecognitionManager(adapter, RecognizerProfile(source=source),
                                             finalize_timeout_ms=500)
                  for source, adapter in adapters.items())
    manager = ModeAwareStreamingRecognitionManager(lanes, bias_vocabulary_mode="off")
    try:
        manager.start()
        ticket = manager.begin_utterance(speech_start("grid-route"), routing_mode=mode, routing_generation=42)
        manager.accept_frame(speech_frame("grid-route", b"immutable", 1))
        manager.finalize_utterance(speech_end("grid-route", b"immutable"))
        outcome = require_outcome(ticket)
        assert tuple(source.source for source in outcome.sources) == sources
        assert ticket.regular_fallback_allowed == (
            mode not in {"grid_transient", "grid_sticky", "show_transient", "show_sticky"}
        )
        assert not ticket.transient_general_safety_veto
        for source, adapter in adapters.items():
            assert bool(adapter.accepted) == (source in sources)
            assert adapter.finish_count == (1 if source in sources else 0)
    finally:
        assert manager.stop(time.monotonic() + 2)


def test_disabling_grid_omits_the_extra_lane():
    loaded = load_config()
    config = replace(
        loaded,
        grid=GridConfig(enabled=False),
        show=replace(loaded.show, enabled=True),
    )
    manager = _make_recognition_manager(config, object(), ("[unk]",), "off")
    assert manager.configured_sources == ("general", "show_number", "correction_number")


def test_bootstrap_restricts_one_shot_routes_and_keeps_only_modal_control_words():
    loaded = load_config()
    config = replace(
        loaded,
        grid=replace(loaded.grid, enabled=True),
        show=replace(loaded.show, enabled=True),
    )
    # Modal control words come from the mode and microphone commands themselves.
    specs = tuple(
        spec
        for name in ("core.meta", "core.grid_show")
        for spec in load_pack_file(f"config/commands/{name}.yaml").specs
    )
    manager = _make_recognition_manager(config, object(), ("press", "[unk]"), "off", specs=specs)
    assert not manager.transient_general_safety_veto
    for source in ("show_number", "grid_label"):
        grammar = manager._by_source[source].adapter._grammar
        assert {"grid", "show", "on", "off", "microphone", "stop", "listening", "sleep", "[unk]"} <= set(grammar)
        assert {"press", "kb", "potato", "dictation"}.isdisjoint(grammar)
    assert manager._by_source["general"].adapter._grammar is None
    grid_grammar = set(manager._by_source["grid_label"].adapter._grammar)
    assert {"c", "t", "u", "up", "down", "left", "right"} <= grid_grammar
    assert {"b", "m", "q", "r"}.isdisjoint(grid_grammar)
    # 'Up' may already belong to a microphone alias; Grid must not alter Show's grammar.
    assert manager._by_source["show_number"].adapter._grammar == overlay_grammar_words(
        build_show_number_grammar(config.number_catalog, maximum=show_target_numbers(config.show.max_targets)[-1]),
        specs,
    )


def test_modal_grammar_and_execution_share_configured_microphone_aliases():
    specs = load_pack_file("config/commands/core.meta.yaml").specs
    sleep = next(spec for spec in specs if spec.id == "meta.sleep")
    custom = (replace(sleep, spoken_patterns=("please stop hearing me",)),)
    assert "please stop hearing me" in overlay_control_phrases(custom)
    for grammar in (GridCodeParser().grammar(), build_show_number_grammar(maximum=999)):
        assert {"please", "stop", "hearing", "me"} <= set(overlay_grammar_words(grammar, custom))
    assert "press <keys>" not in overlay_control_phrases(specs)


@pytest.mark.parametrize(("mode", "source"), [("grid", "grid_label"), ("show", "show_number")])
@pytest.mark.parametrize("enabled", [True, False])
def test_overlay_worker_uses_navigation_words_only_for_sticky_admissions(mode, source, enabled):
    loaded = load_config()
    config = replace(
        loaded, grid=replace(loaded.grid, enabled=True),
        commands=replace(loaded.commands, overlay_navigation_enabled=enabled),
    )
    specs = tuple(
        spec for pack in ("navigation", "editing", "meta")
        for spec in load_pack_file(f"config/commands/core.{pack}.yaml").specs
    )
    manager = _make_recognition_manager(config, object(), ("[unk]",), "off", specs=specs)
    lane = manager._by_source[source]

    class GrammarAdapter(FakeAdapter):
        grammar = lane.adapter._grammar

        def apply_grammar(self, grammar):
            self._own()
            self.grammar = grammar

        def start_utterance(self, profile):
            super().start_utterance(profile)
            used.append(set(self.grammar))

    used = []
    lane.adapter = GrammarAdapter(AdapterFinalResult("success", text="one"))
    try:
        manager.start()
        # End on a one-shot to prove the lane restores its base grammar after sticky use.
        for index, lifetime in enumerate(("transient", "sticky", "transient")):
            utterance_id = f"overlay-grammar-{index}"
            ticket = manager.begin_utterance(speech_start(utterance_id), routing_mode=f"{mode}_{lifetime}")
            manager.accept_frame(speech_frame(utterance_id, b"immutable", 1))
            manager.finalize_utterance(speech_end(utterance_id, b"immutable"))
            outcome = require_outcome(ticket)
            assert tuple(result.source for result in outcome.sources) == (source,)
            assert outcome.sources[0].status == "success"
            manager.release_ticket(utterance_id)
    finally:
        assert manager.stop(time.monotonic() + 2)
    words = {"copy", "paste", "tab", "switch", "press"}
    assert used[0] == used[2]
    assert words.isdisjoint(used[0])
    assert (words & used[1]) == (words if enabled else set())
    assert {"cut", "dictation", "potato"}.isdisjoint(used[1])


@pytest.mark.parametrize("sticky", [False, True])
def test_probe_uses_same_parser_but_never_executes_actions(sticky):
    parser = GridCodeParser()
    # The controls the probe passes are the shipped commands' own Grid/Show phrases.
    controls = mode_control_phrases(load_command_packs("config/commands").specs)
    for phrase in PHRASES:
        interaction = parser.parse_interaction(phrase)
        passed, _reason, label, directions = evaluate_take(
            parser, phrase, None, phrase, sticky=sticky, controls=controls,
        )
        assert passed, phrase
        assert label == (
            None if interaction.action is None else interaction.action.label
        )
        expected_directions = (
            interaction.directions
            if (
                interaction.action is not None
                or interaction.pointer_action is not None
                or interaction.reason == "complete_directions"
            )
            else ()
        )
        assert directions == expected_directions
    # B and O are excluded from grid labels, so even a spaced ASR spelling of "box"
    # must remain a non-action rather than becoming a false click proposal.
    assert evaluate_take(parser, "box", "b o x", "b o x")[0] is True
    assert evaluate_take(parser, "see twelve", "c one three", "c one three")[0] is False


@pytest.mark.parametrize("sticky", [False, True])
def test_grid_probe_accepts_repaired_constrained_code(sticky):
    assert evaluate_take(
        GridCodeParser(), "kay see two", "k c two" if sticky else None,
        "k c to", sticky=sticky,
    ) == (True, "complete_code", "KC2", ())


@pytest.mark.parametrize("sticky", [False, True])
def test_probe_rejects_false_or_wrong_direction_proposals(sticky):
    parser = GridCodeParser()
    for expected, emitted in (("box", "up"), ("up two", "up"), ("left", "right")):
        passed, _reason, label, directions = evaluate_take(
            parser, expected, emitted if sticky else None, emitted, sticky=sticky,
        )
        assert not passed
        assert label is None
        assert directions == (emitted,)


@pytest.mark.parametrize(
    ("phrase", "button", "count", "kind"),
    [
        ("c h one", "left", 1, "click"),
        ("click c h one", "left", 1, "click"),
        ("left c h one", "left", 1, "click"),
        ("left click c h one", "left", 1, "click"),
        ("double c h one", "left", 2, "click"),
        ("double click c h one", "left", 2, "click"),
        ("right c h one", "right", 1, "click"),
        ("right click c h one", "right", 1, "click"),
        ("write c h one", "right", 1, "click"),
        ("write click c h one", "right", 1, "click"),
        ("middle c h one", "middle", 1, "click"),
        ("middle click c h one", "middle", 1, "click"),
        ("move c h one", "left", 1, "move"),
    ],
)
def test_grid_pointer_verbs_survive_the_shared_prefix_parser(phrase, button, count, kind):
    action = GridCodeParser().parse(phrase).action
    assert action is not None, phrase
    assert (action.label, action.kind, action.button, action.click_count) == (
        "CH1", kind, button, count,
    )
    assert action.modifiers == ()


def test_grid_accepts_the_write_homophone_as_a_direction_or_explicit_right_click():
    parser = GridCodeParser()
    assert parser.parse("write c h one").action == parser.parse("right c h one").action
    assert "write" in parser.grammar()
    assert parse_grid_direction("right") == "right"
    assert parse_grid_direction("write") == "right"
    interaction = parser.parse_interaction("write c h one")
    assert interaction.directions == ("right",)
    assert interaction.action is not None and interaction.action.button == "left"
    explicit = parser.parse_interaction("write click c h one")
    assert explicit.directions == ()
    assert explicit.action is not None and explicit.action.button == "right"


@pytest.mark.parametrize("verb", ["double", "left", "right", "write", "middle"])
def test_grid_never_penalizes_a_redundant_click(verb):
    parser = GridCodeParser()
    assert parser.parse(f"{verb} click c h one").action == parser.parse(f"{verb} c h one").action


@pytest.mark.parametrize(
    ("phrase", "reason"),
    [
        ("control c h one", "modifier_requires_click"),
        ("control control click c h one", "repeated_modifier"),
        ("control move c h one", "modifier_requires_click"),
    ],
)
def test_grid_reports_the_shared_prefix_refusals(phrase, reason):
    parse = GridCodeParser().parse(phrase)
    assert parse.action is None
    assert parse.reason == reason
    assert parse.intended_grid


def test_left_and_right_need_click_to_select_a_button_before_a_code():
    parser = GridCodeParser()
    for word in ("left", "right"):
        assert parse_grid_direction(word) == word
        assert resolve_grid_utterance(
            parser, sticky=True, constrained_text=word, general_text=word,
        ).disposition == "shift"
        implicit = resolve_grid_utterance(
            parser, sticky=True, constrained_text=f"{word} c h one", general_text=None,
        )
        assert implicit.directions == (word,)
        assert implicit.action is not None and implicit.action.button == "left"
        explicit = resolve_grid_utterance(
            parser, sticky=True, constrained_text=f"{word} click c h one", general_text=None,
        )
        assert explicit.directions == ()
        assert explicit.action is not None and explicit.action.button == word
