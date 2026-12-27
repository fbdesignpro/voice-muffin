# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from voice_muffin.core.events import AudioFormat


def test_20ms_chunk_size_for_16khz_mono_int16() -> None:
    audio_format = AudioFormat(sample_rate=16000, channels=1, sample_width_bytes=2)

    assert audio_format.bytes_for_ms(20) == 640


def test_one_second_size_for_16khz_mono_int16() -> None:
    audio_format = AudioFormat(sample_rate=16000, channels=1, sample_width_bytes=2)

    assert audio_format.bytes_per_second == 32000

