# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

import pytest

from voice_muffin.audio.wav_io import write_wav
from voice_muffin.core.config import EndpointingConfig
from voice_muffin.core.events import AudioFormat, SpeechEnd
from voice_muffin.devtools import whisper_benchmark
from voice_muffin.devtools.output import UtteranceDebugWriter
from voice_muffin.devtools.whisper_benchmark import (
    BenchmarkVariant,
    DecodeMeasurement,
    build_variants,
    cohort_for_path,
    shape_model_report,
)


def test_repeated_cli_flags_build_the_full_variant_matrix() -> None:
    args = whisper_benchmark._parse_args(
        [
            "--audio-dir",
            "recordings",
            "--model-dir",
            "models/whisper/base.en",
            "--model-dir",
            "models/whisper/small.en",
            "--compute-type",
            "int8",
            "--compute-type",
            "float32",
            "--beam-size",
            "1",
            "--beam-size",
            "5",
            "--suppress",
            "none",
            "--suppress",
            "punctuation-digits",
            "--repeat",
            "4",
        ]
    )
    variants = build_variants(
        args.model_dir,
        args.compute_type,
        args.beam_size,
        args.suppress,
    )

    assert len(variants) == 16
    assert variants[0] == BenchmarkVariant(
        Path("models/whisper/base.en"),
        "int8",
        1,
        "none",
    )
    assert variants[-1] == BenchmarkVariant(
        Path("models/whisper/small.en"),
        "float32",
        5,
        "punctuation-digits",
    )
    assert args.repeat == 4


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("command_select.wav", "command"),
        ("dictation_short_one.wav", "dictation_short"),
        ("dictation_long_passage.wav", "dictation_long"),
        ("misc.wav", None),
    ],
)
def test_filename_prefix_selects_cohort(name: str, expected: str | None) -> None:
    assert cohort_for_path(Path(name)) == expected


def test_report_excludes_warmup_and_groups_only_tagged_cohorts() -> None:
    variant = BenchmarkVariant(Path("base.en"), "int8", 5, "punctuation")
    warmup = _measurement("command_warm.wav", 9000.0, repeat_index=None)
    timed = (
        _measurement("command_one.wav", 100.0, repeat_index=1),
        _measurement("command_one.wav", 200.0, repeat_index=2),
        _measurement("command_two.wav", 600.0, repeat_index=1),
        _measurement("dictation_short_one.wav", 800.0, repeat_index=1),
        _measurement("dictation_short_two.wav", 1200.0, repeat_index=1),
        _measurement("untagged.wav", 2000.0, repeat_index=1),
    )

    report = shape_model_report(
        Path("base.en"),
        "int8",
        variant,
        warmup,
        ((variant, timed),),
    )
    shaped = report["variants"][0]
    overall = shaped["latency"]["overall"]
    command = shaped["latency"]["cohorts"]["command"]

    assert report["warmup"]["decode_ms"] == 9000.0
    assert overall["samples"] == 6
    assert overall["p50"]["ms"] == 600.0
    assert overall["p90"]["ms"] == 2000.0
    assert not overall["p90"]["within_quality_1000_ms"]
    assert command["samples"] == 3
    assert command["p50"]["ms"] == 200.0
    assert not command["p90"]["within_live_500_ms"]
    assert command["p90"]["within_quality_1000_ms"]
    assert shaped["latency"]["cohorts"]["dictation_long"] is None
    assert all(row["decode_ms"] != 9000.0 for row in shaped["measurements"])
    assert shaped["measurements"][0]["raw_transcript"] == " exact, text"
    assert shaped["measurements"][0]["removed_characters"] == [","]


def test_hotwords_file_joins_nonblank_lines_exactly(tmp_path: Path) -> None:
    hotwords = tmp_path / "hotwords.txt"
    hotwords.write_text("select all\n\n show one hundred \n", encoding="utf-8")

    assert whisper_benchmark._load_hotwords(hotwords) == "select all show one hundred"


def test_decode_drains_lazy_segments_inside_timed_region(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drained: list[bool] = []

    class Segment:
        text = " exact text"

    class FakeModel:
        def transcribe(self, _path: str, **_options: object) -> tuple[object, object]:
            def segments():  # type: ignore[no-untyped-def]
                drained.append(True)
                yield Segment()

            return segments(), object()

    ticks = iter((1_000_000, 3_500_000))
    monkeypatch.setattr(
        whisper_benchmark.time,
        "perf_counter_ns",
        lambda: next(ticks),
    )

    decode_ms, text = whisper_benchmark._decode(
        FakeModel(),
        Path("sample.wav"),
        options={},
    )

    assert drained == [True]
    assert decode_ms == 2.5
    assert text == " exact text"


def test_incomplete_model_fails_before_optional_provider_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav_path = tmp_path / "command_test.wav"
    write_wav(wav_path, b"\0\0" * 160, AudioFormat(16000, 1, 2))
    model_dir = tmp_path / "models" / "base.en"
    model_dir.mkdir(parents=True)
    args = whisper_benchmark._parse_args(
        [
            "--audio-dir",
            str(wav_path),
            "--model-dir",
            str(model_dir),
        ]
    )
    monkeypatch.setattr(
        whisper_benchmark,
        "load_faster_whisper",
        lambda: pytest.fail("incomplete manifest reached the provider loader"),
    )

    with pytest.raises(FileNotFoundError, match="fetch_whisper_model"):
        whisper_benchmark.run_benchmark(args)


def test_recording_file_prefix_labels_wav_json_and_event_paths(tmp_path: Path) -> None:
    writer = UtteranceDebugWriter(
        tmp_path,
        AudioFormat(16000, 1, 2),
        EndpointingConfig(),
        save_utterance_wavs=True,
        save_event_log=True,
        allow_sensitive_audio_persistence=True,
        file_prefix="dictation_short_",
    )
    writer.handle(
        SpeechEnd(
            "utt_1",
            1.0,
            1.1,
            b"\0\0" * 160,
            AudioFormat(16000, 1, 2),
            "end_silence",
        )
    )

    assert (tmp_path / "utterances" / "dictation_short_utt_1.wav").is_file()
    assert (tmp_path / "utterances" / "dictation_short_utt_1.json").is_file()
    assert '"wav":"utterances/dictation_short_utt_1.wav"' in (
        tmp_path / "events.jsonl"
    ).read_text(encoding="utf-8")


def test_recording_file_prefix_rejects_path_components(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="literal file-name prefix"):
        UtteranceDebugWriter(
            tmp_path,
            AudioFormat(16000, 1, 2),
            EndpointingConfig(),
            file_prefix="../command_",
        )


def _measurement(
    name: str,
    decode_ms: float,
    *,
    repeat_index: int | None,
) -> DecodeMeasurement:
    path = Path(name)
    return DecodeMeasurement(
        audio_file=path,
        cohort=cohort_for_path(path),
        repeat_index=repeat_index,
        decode_ms=decode_ms,
        raw_transcript=" exact, text",
        transcript=" exact text",
        removed_characters=(",",),
    )
