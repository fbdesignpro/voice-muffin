# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from voice_muffin.audio.spans import (
    CanonicalAudioStore,
    CanonicalUtteranceAudio,
    SampleSpan,
)
from voice_muffin.core.events import AudioFormat, SpeechEnd

MONO = AudioFormat(16000, 1, 2)
STEREO = AudioFormat(48000, 2, 2)


@pytest.mark.parametrize(
    ("start", "end", "error"),
    [
        (True, 2, TypeError),
        (0, False, TypeError),
        (-1, 1, ValueError),
        (1, 1, ValueError),
        (2, 1, ValueError),
    ],
)
def test_sample_span_rejects_non_integer_empty_negative_and_reversed_ranges(
    start: object,
    end: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        SampleSpan(start, end)  # type: ignore[arg-type]


def test_canonical_audio_counts_mono_and_multichannel_sample_frames() -> None:
    mono_pcm = bytes(range(12))
    stereo_pcm = bytes(range(24))

    mono = CanonicalUtteranceAudio("mono", MONO, mono_pcm, 6)
    stereo = CanonicalUtteranceAudio("stereo", STEREO, stereo_pcm, 6)

    assert mono.sample_count == 6
    assert mono.bytes_per_sample_frame == 2
    assert stereo.sample_count == 6
    assert stereo.bytes_per_sample_frame == 4
    assert stereo.slice(SampleSpan(1, 4)) == stereo_pcm[4:16]


def test_canonical_audio_rejects_mutable_unaligned_and_miscounted_pcm() -> None:
    with pytest.raises(TypeError, match="immutable bytes"):
        CanonicalUtteranceAudio("mutable", MONO, bytearray(4), 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="aligned"):
        CanonicalUtteranceAudio("unaligned", MONO, b"odd", 1)
    with pytest.raises(ValueError, match="sample_count"):
        CanonicalUtteranceAudio("miscounted", MONO, b"\0" * 4, 3)


def test_slice_and_chunk_iteration_cover_exact_range_without_gap_or_duplicate() -> None:
    pcm = b"".join(value.to_bytes(2, "little") for value in range(12))
    audio = CanonicalUtteranceAudio("chunked", MONO, pcm, 12)
    span = SampleSpan(2, 11)

    chunks = tuple(audio.iter_chunks(span, max_samples=4))

    assert [len(chunk) for chunk in chunks] == [8, 8, 2]
    assert b"".join(chunks) == audio.slice(span) == pcm[4:22]
    with pytest.raises(ValueError, match="beyond"):
        audio.slice(SampleSpan(11, 13))
    with pytest.raises(TypeError, match="integer"):
        tuple(audio.iter_chunks(span, True))
    with pytest.raises(ValueError, match="positive"):
        tuple(audio.iter_chunks(span, 0))


def test_speech_end_wrapper_reuses_the_exact_endpoint_pcm_object() -> None:
    pcm = b"\1\0" * 8
    event = SpeechEnd("endpoint", 1.0, 2.0, pcm, MONO, "manual_stop")

    audio = CanonicalUtteranceAudio.from_speech_end(event)

    assert audio.pcm is event.pcm
    assert audio.sample_count == 8


def test_store_lease_is_utterance_bound_read_only_and_idempotently_released() -> None:
    store = CanonicalAudioStore()
    pcm = b"\1\0\2\0\3\0\4\0"
    audio = CanonicalUtteranceAudio("leased", MONO, pcm, 4)
    assert store.retain(audio)

    with pytest.raises(KeyError, match="other"):
        store.lease("other")
    with pytest.raises(ValueError, match="format"):
        store.lease("leased", expected_format=STEREO)

    lease = store.lease("leased", expected_format=MONO)
    assert lease.utterance_id == "leased"
    assert lease.pcm is pcm
    assert lease.slice(SampleSpan(1, 3)) == pcm[2:6]
    assert b"".join(lease.iter_chunks(SampleSpan(0, 4), 3)) == pcm

    assert store.release_retained("leased", "transaction_complete")
    with pytest.raises(KeyError, match="leased"):
        store.lease("leased")
    # An already-issued lease remains usable until its own terminal release.
    assert lease.slice(SampleSpan(0, 1)) == pcm[:2]
    assert lease.release()
    assert not lease.release()
    with pytest.raises(RuntimeError, match="released"):
        lease.slice(SampleSpan(0, 1))
    with pytest.raises(RuntimeError, match="released"):
        _ = lease.pcm

    diagnostics = store.diagnostics()
    assert diagnostics.retained_utterance_count == 0
    assert diagnostics.active_lease_count == 0
    assert diagnostics.released_utterance_count == 1
    assert diagnostics.replay_request_count == 3
    assert diagnostics.requested_sample_count == 7
    assert diagnostics.release_reasons == (
        ("consumer_released", 1),
        ("transaction_complete", 1),
    )


def test_store_replay_iterator_fails_closed_if_lease_releases_midstream() -> None:
    store = CanonicalAudioStore()
    store.retain(CanonicalUtteranceAudio("iterator", MONO, b"\0" * 12, 6))
    lease = store.lease("iterator")
    chunks = lease.iter_chunks(SampleSpan(0, 6), 2)

    assert next(chunks) == b"\0" * 4
    assert lease.release()
    with pytest.raises(RuntimeError, match="released"):
        next(chunks)
    assert store.release_retained("iterator", "cancelled")
