# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import json
from itertools import product

import pytest

from voice_muffin.devtools import correct_preview, prepare_homophones
from voice_muffin.phonetics.pronunciation import PronunciationService


def test_preview_json_offline_and_exact_text(tmp_path, capsys):
    # The numbered list, whatever the shipped `column_view` says.
    assert correct_preview.main(["--text", "Write to the principle", "--lexicon-dir", str(tmp_path), "--no-phones", "--json", "--flat"]) == 0
    data = json.loads(capsys.readouterr().out)
    by_text = {c["resulting_text"]: c for c in data["candidates"]}
    candidate = by_text["Right to the principle"]
    # M132: exact observed text, labelled; the learned key folds it.
    assert candidate["learning"][0]["heard"] == "Write"
    assert candidate["learning"][0]["heard_source"] == "observed"
    assert candidate["expected_visible"] == "Write"
    assert candidate["applied_text"] == "Right"
    assert "Write to the principal" in by_text
    assert data["summary"]["pronunciation_status"] == "provider_unavailable"
    assert data["summary"]["replays"] == data["summary"]["replay_ms"] == 0
    assert "deliberately skipped" in data["summary"]["pronunciation_detail"]
    assert list(tmp_path.iterdir()) == []


def test_preview_human_output_escapes_controls(tmp_path, capsys):
    assert correct_preview.main(["--text", "write\x1b[2J", "--lexicon-dir", str(tmp_path), "--no-phones"]) == 0
    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "summary: pronunciation_status=provider_unavailable replays=0" in output


@pytest.mark.parametrize("context", ['[]', '{"unknown":1}', '{"before_text":"x"}', '{"source":"wrong"}', '{"source":"captured","before_text":2}'])
def test_invalid_context(context, tmp_path, capsys):
    assert correct_preview.main(["--text", "write", "--context-json", context, "--lexicon-dir", str(tmp_path), "--no-phones"]) == 1
    assert "correct_preview:" in capsys.readouterr().err


def test_context_and_store_load_errors(tmp_path, capsys):
    context = correct_preview.parse_context('{"source":"captured","before_text":"school"}')
    assert context.before_text == "school"
    (tmp_path / "vocabulary.json").write_text("invalid", encoding="utf-8")
    assert correct_preview.main(["--text", "write", "--lexicon-dir", str(tmp_path), "--no-phones"]) == 1
    assert "vocabulary" in capsys.readouterr().err


def test_generator_bounded_batches_and_equal_nonempty_phones():
    calls = []

    class Provider:
        identity = "test"

        def pronounce(self, words):
            calls.append(tuple(words))
            return tuple((word[0],) if word[0] < "e" else () for word in words)

    words = frozenset("".join(chars) for chars in product("abcdefghijk", repeat=3))
    # Most groups are deliberately oversized: they must not be arbitrarily split.
    assert prepare_homophones.propose_sets(words, PronunciationService(provider=Provider())) == ()
    assert len(calls) > 1
    assert max(map(len, calls)) <= prepare_homophones.PREPARATION_BATCH_SIZE
    words = frozenset(("aa", "ab", "ba", "bb", "empty"))
    assert prepare_homophones.propose_sets(words, PronunciationService(provider=Provider())) == (("aa", "ab"), ("ba", "bb"))
