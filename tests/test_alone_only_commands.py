# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.recognition.arbitration import Phase3CandidateArbitrator
from voice_muffin.recognition.model import RecognitionCandidate


def test_shipped_ed_is_no_longer_a_command() -> None:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors
    assert "core.editing.ed" not in {spec.id for spec in loaded.specs}

    arbitration = Phase3CandidateArbitrator().resolve(
        (
            _candidate("general", "ed"),
            _candidate("command_bias", "ed"),
        ),
        CommandResolver(loaded.specs),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert arbitration.status == "selected"
    assert arbitration.selected_source == "general"
    assert arbitration.selected is not None
    assert arbitration.selected.program is not None
    assert arbitration.selected.program.form == "plain_payload"
    assert arbitration.selected.program.payload is not None
    assert arbitration.selected.program.payload.fallback_text == "ed"


def _candidate(source: str, text: str) -> RecognitionCandidate:
    return RecognitionCandidate(
        source=source,  # type: ignore[arg-type]
        text=text,
        tokens=tuple(text.split()),
    )
