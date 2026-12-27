# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from voice_muffin.core.config import load_config
from voice_muffin.recognition.model import BiasVocabularyMode
from voice_muffin.runtime.bootstrap import (
    RuntimeEnvironment,
    SessionOptions,
    build_session,
)
from voice_muffin.runtime.events import MicStateChanged, UtteranceOutcome
from voice_muffin.runtime.explanation import ExplanationCollector


@pytest.mark.parametrize("configured_retention", range(1, 40))
def test_gui_floor_raises_configured_retention_through_thirty_nine(
    configured_retention: int,
) -> None:
    bundle = _bundle(configured_retention, floor=40)

    assert bundle.session.explanation_collector.retention_count == 40
    bundle.session.stop()


@pytest.mark.parametrize("configured_retention", (40, 41, 50, 80))
def test_gui_floor_preserves_larger_configured_retention(
    configured_retention: int,
) -> None:
    bundle = _bundle(configured_retention, floor=40)

    assert (
        bundle.session.explanation_collector.retention_count
        == configured_retention
    )
    bundle.session.stop()


def test_non_gui_session_uses_configured_retention_without_floor() -> None:
    bundle = _bundle(3, floor=None)

    assert bundle.session.explanation_collector.retention_count == 3
    bundle.session.stop()


def test_ten_cards_plus_thirty_filtered_utterances_preserve_oldest_revision() -> None:
    collector = ExplanationCollector(retention_count=40)
    collector.start()
    visible_ids = [f"visible-{index}" for index in range(10)]
    for utterance_id in visible_ids:
        assert collector.submit(_outcome(utterance_id, "meaningful"))
    for index in range(30):
        assert collector.submit(_outcome(f"noise-{index}", ""))
    assert collector.flush()
    before = collector.get(visible_ids[0])
    assert before is not None

    assert collector.submit(
        MicStateChanged("awake", "asleep", visible_ids[0], origin="api")
    )
    assert collector.flush()
    after = collector.get(visible_ids[0])

    assert after is not None
    assert after.revision > before.revision
    assert collector.shutdown()


def test_churn_beyond_noise_buffer_evicts_oldest_visible_record() -> None:
    collector = ExplanationCollector(retention_count=40)
    collector.start()
    for index in range(10):
        assert collector.submit(_outcome(f"visible-{index}", "meaningful"))
    for index in range(31):
        assert collector.submit(_outcome(f"noise-{index}", ""))
    assert collector.flush()

    assert collector.get("visible-0") is None
    assert collector.shutdown()


def test_session_options_validate_retention_floor() -> None:
    for value in (0, -1, True):
        with pytest.raises(ValueError, match="positive integer"):
            SessionOptions(explanation_retention_floor=value)  # type: ignore[arg-type]


def _bundle(configured_retention: int, *, floor: int | None):
    loaded = load_config()
    config = replace(
        loaded,
        explanation=replace(
            loaded.explanation,
            retention_count=configured_retention,
        ),
        recognition=replace(
            loaded.recognition,
            bias_vocabulary="off",
            quality=replace(loaded.recognition.quality, enabled=False),
        ),
    )
    environment = RuntimeEnvironment(
        config=config,
        specs=(),
        pack_diagnostics=(),
        model=object(),
        grammar_words=("[unk]",),
        selected_bias=_bias_off(),
    )
    return build_session(
        environment,
        SessionOptions(
            transcribe_only=True,
            explanation_retention_floor=floor,
        ),
    )


def _bias_off() -> BiasVocabularyMode:
    return "off"


def _outcome(utterance_id: str, text: str) -> UtteranceOutcome:
    return UtteranceOutcome(
        utterance_id=utterance_id,
        text=text,
        status="success",
        snapshot_id=f"snapshot-{utterance_id}",
        text_length=len(text),
    )
