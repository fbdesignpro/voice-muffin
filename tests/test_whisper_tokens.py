# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from voice_muffin.recognition import whisper_tokens
from voice_muffin.recognition.whisper_tokens import (
    COMMAND_BANNED_CHARACTERS,
    QUALITY_BANNED_CHARACTERS,
    build_suppress_token_ids,
    guard_banned_characters,
    preflight_whisper_model,
    production_decode_options,
    tokenizer_id_to_text,
)


def test_suppress_builder_scans_merged_text_and_excludes_control_ids() -> None:
    vocabulary = {
        0: "hello",
        1: ",",
        2: " merged.",
        3: "don't",
        4: "7",
        5: "<|endoftext|>",
        6: "<|startoftranscript|>",
        7: "<|0.00|>",
    }

    punctuation = build_suppress_token_ids(
        vocabulary,
        5,
        QUALITY_BANNED_CHARACTERS,
    )
    punctuation_digits = build_suppress_token_ids(
        vocabulary,
        5,
        COMMAND_BANNED_CHARACTERS,
    )

    assert punctuation == (1, 2)
    assert punctuation_digits == (1, 2, 4)
    assert not {5, 6, 7}.intersection(punctuation_digits)


def test_banned_sets_exempt_apostrophes_and_command_is_strict_superset() -> None:
    assert "'" not in QUALITY_BANNED_CHARACTERS
    assert "'" not in COMMAND_BANNED_CHARACTERS
    assert QUALITY_BANNED_CHARACTERS < COMMAND_BANNED_CHARACTERS
    assert COMMAND_BANNED_CHARACTERS - QUALITY_BANNED_CHARACTERS == set(
        "0123456789"
    )


def test_post_decode_guard_reports_every_exact_removal_and_clean_noop() -> None:
    adversarial = "safe" + "".join(sorted(COMMAND_BANNED_CHARACTERS))

    guarded = guard_banned_characters(adversarial, COMMAND_BANNED_CHARACTERS)
    clean = guard_banned_characters("don't stop", QUALITY_BANNED_CHARACTERS)

    assert guarded.text == "safe"
    assert guarded.removed_characters == tuple(sorted(COMMAND_BANNED_CHARACTERS))
    assert guarded.changed
    assert clean.text == "don't stop"
    assert clean.removed_characters == ()
    assert not clean.changed


def test_manifest_preflight_requires_tokenizer_and_vocabulary_without_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "base.en"
    model_dir.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
        (model_dir / name).write_text(name, encoding="utf-8")

    monkeypatch.setattr(
        whisper_tokens,
        "load_faster_whisper",
        lambda: pytest.fail("manifest preflight attempted a provider or network load"),
    )
    assert preflight_whisper_model(model_dir) == model_dir.resolve()

    (model_dir / "tokenizer.json").unlink()
    with pytest.raises(FileNotFoundError, match="tokenizer.json.*fetch_whisper_model"):
        preflight_whisper_model(model_dir)

    (model_dir / "tokenizer.json").write_text("tokenizer", encoding="utf-8")
    (model_dir / "vocabulary.txt").unlink()
    with pytest.raises(FileNotFoundError, match=r"vocabulary\.\*.*fetch_whisper_model"):
        preflight_whisper_model(model_dir)


def test_lazy_import_error_names_optional_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_import(name: str) -> Any:
        assert name == "faster_whisper"
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(whisper_tokens.importlib, "import_module", missing_import)

    with pytest.raises(RuntimeError, match="'whisper' extra"):
        whisper_tokens.load_faster_whisper()


def test_production_options_are_explicit_and_keep_default_suppression() -> None:
    options = production_decode_options(
        beam_size=3,
        suppress_token_ids=(7, 2, 7),
        hotwords="select all",
        initial_prompt="plain words",
    )

    assert options == {
        "language": "en",
        "task": "transcribe",
        "condition_on_previous_text": False,
        "without_timestamps": True,
        "vad_filter": False,
        "beam_size": 3,
        "suppress_tokens": [-1, 2, 7],
        "hotwords": "select all",
        "initial_prompt": "plain words",
    }


def test_tokenizer_vocabulary_adapter_decodes_every_id_without_skipping_specials() -> None:
    class FakeTokenizer:
        def get_vocab(self) -> dict[str, int]:
            return {"hello": 0, "<|endoftext|>": 2, ".": 1}

        def token_to_id(self, token: str) -> int | None:
            return 2 if token == "<|endoftext|>" else None

        def decode(
            self,
            ids: list[int],
            *,
            skip_special_tokens: bool,
        ) -> str:
            assert not skip_special_tokens
            return {0: "hello", 1: ".", 2: "<|endoftext|>"}[ids[0]]

    id_to_text, eot = tokenizer_id_to_text(FakeTokenizer())

    assert eot == 2
    assert id_to_text == {0: "hello", 1: ".", 2: "<|endoftext|>"}


def _real_model() -> Any:
    faster_whisper = pytest.importorskip(
        "faster_whisper",
        reason="requires the optional 'whisper' extra",
    )
    model_root = Path("models/whisper")
    for name in ("base.en", "small.en", "distil-small.en"):
        candidate = model_root / name
        try:
            model_dir = preflight_whisper_model(candidate)
        except FileNotFoundError:
            continue
        return faster_whisper.WhisperModel(
            str(model_dir),
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
    pytest.skip("requires a model fetched under models/whisper")


@pytest.fixture(scope="module")
def real_model() -> Any:
    return _real_model()


@pytest.mark.model
def test_real_tokenizer_control_ids_are_never_suppressed(real_model: Any) -> None:
    from faster_whisper.tokenizer import Tokenizer

    tokenizer = real_model.hf_tokenizer
    wrapped = Tokenizer(
        tokenizer,
        real_model.model.is_multilingual,
        task="transcribe",
        language="en",
    )
    id_to_text, eot = tokenizer_id_to_text(tokenizer)
    punctuation = build_suppress_token_ids(
        id_to_text,
        eot,
        QUALITY_BANNED_CHARACTERS,
    )
    punctuation_digits = build_suppress_token_ids(
        id_to_text,
        eot,
        COMMAND_BANNED_CHARACTERS,
    )

    control_ids = {
        wrapped.eot,
        wrapped.sot,
        wrapped.timestamp_begin,
    }
    assert all(token_id >= eot for token_id in control_ids)
    assert not control_ids.intersection(punctuation)
    assert not control_ids.intersection(punctuation_digits)


@pytest.mark.model
def test_real_tokenizer_banned_characters_are_suppressed_or_guarded(
    real_model: Any,
) -> None:
    tokenizer = real_model.hf_tokenizer
    id_to_text, eot = tokenizer_id_to_text(tokenizer)
    punctuation = set(
        build_suppress_token_ids(id_to_text, eot, QUALITY_BANNED_CHARACTERS)
    )
    punctuation_digits = set(
        build_suppress_token_ids(id_to_text, eot, COMMAND_BANNED_CHARACTERS)
    )

    for character in COMMAND_BANNED_CHARACTERS:
        encoded_ids = tokenizer.encode(character, add_special_tokens=False).ids
        expected = punctuation_digits if character.isdigit() else punctuation
        if encoded_ids and all(token_id in expected for token_id in encoded_ids):
            continue
        assert not character.isascii(), (
            f"ASCII banned character {character!r} escaped decode-time suppression"
        )
        guarded = guard_banned_characters(character, {character})
        assert guarded.text == ""
        assert guarded.removed_characters == (character,)


@pytest.mark.model
def test_real_model_drains_one_local_decode(real_model: Any) -> None:
    segments, _info = real_model.transcribe(
        "tests/fixtures/audio/voice-muffin.wav",
        **production_decode_options(beam_size=1),
    )

    assert isinstance("".join(segment.text for segment in segments), str)
