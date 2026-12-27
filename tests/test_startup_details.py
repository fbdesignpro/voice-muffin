# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""DEBUG → Startup details: active records, attempted changes and the ignored-file warning."""

from __future__ import annotations

from pathlib import Path

from voice_muffin.core.config import load_settings, locate_default_config
from voice_muffin.core.model_paths import ModelLookupAttempt, ModelResolution
from voice_muffin.core.startup_evidence import (
    EvidenceRecord,
    model_lookup_records,
    settings_records,
)
from voice_muffin.gui.presenter import (
    Presenter,
    QualityModelReloadedMsg,
    QualityModelReloadPhaseMsg,
    SessionDisplayInfo,
    StartupEvidenceMsg,
)
from voice_muffin.gui.startup_details import StartupDetails


def _settings(state: str) -> tuple[EvidenceRecord, ...]:
    return (EvidenceRecord("settings_load", (("state", state), ("write", "allowed"))),)


def _lookup(path: str) -> tuple[EvidenceRecord, ...]:
    resolution = ModelResolution(
        "models/x",
        "whisper",
        (
            ModelLookupAttempt("user", Path(path) / "user", "missing", ("model directory",)),
            ModelLookupAttempt("application", Path(path), "selected"),
        ),
    )
    return model_lookup_records("quality", resolution)


def test_records_outside_an_attempt_become_active() -> None:
    details = StartupDetails()
    assert details.text().startswith("No startup details yet")

    details.record(_settings("applied") + _lookup("A"))

    assert details.revision == 1
    lines = details.text().splitlines()
    assert lines[0] == "Configuration"
    assert lines[1] == "settings_load state=applied write=allowed"
    assert lines[3] == "Model lookup"
    assert lines[4].startswith("model_lookup role=quality origin=user result=missing ")
    assert lines[4].endswith(' missing=["model directory"]')
    assert lines[5].startswith("model_lookup role=quality origin=application result=selected ")


def test_failed_attempt_is_kept_apart_from_the_active_records() -> None:
    details = StartupDetails()
    details.record(_settings("applied") + _lookup("A"))

    details.begin_attempt()
    details.record(_settings("applied") + _lookup("B"))
    assert details.revision == 1
    details.fail_attempt()

    text = details.text()
    active, attempted = text.split("Attempted change (not applied)")
    assert str(Path("A")) in active and str(Path("B")) not in active
    assert str(Path("B")) in attempted
    assert details.revision == 2


def test_successful_attempt_replaces_active_and_clears_a_stale_failure() -> None:
    details = StartupDetails()
    details.record(_settings("applied") + _lookup("A"))
    details.begin_attempt()
    details.record(_lookup("B"))
    details.fail_attempt()

    details.begin_attempt()
    details.record(_lookup("C"))
    details.commit_attempt()

    text = details.text()
    assert "Attempted change" not in text
    assert str(Path("C")) in text
    # Settings records not re-sent by the attempt stay as they were.
    assert "settings_load state=applied" in text


def test_rejected_settings_raise_a_visible_warning(tmp_path: Path) -> None:
    overlay = tmp_path / "settings.toml"
    overlay.write_bytes(b"[whisper]\nbeam_size = 0\n")
    details = StartupDetails()

    details.record(settings_records(load_settings(locate_default_config(), overlay_path=overlay)))

    warning = details.settings_warning()
    assert warning is not None
    assert str(overlay) in warning
    assert "ValueError: whisper.beam_size must be positive" in warning
    details.record(settings_records(load_settings(locate_default_config(), overlay_path=None)))
    assert details.settings_warning() is None


def test_presenter_routes_a_restored_reload_to_the_attempted_section() -> None:
    presenter = Presenter()
    presenter.apply(StartupEvidenceMsg(_settings("applied") + _lookup("A")))

    presenter.apply(QualityModelReloadPhaseMsg("reloading", "vosk-big"))
    presenter.apply(StartupEvidenceMsg(_lookup("B")))
    presenter.apply(QualityModelReloadPhaseMsg("restoring", "whisper-base"))
    presenter.apply(
        QualityModelReloadedMsg(
            SessionDisplayInfo(
                recognition_sources=("general",),
                bias_vocabulary="off",
                mixed_text_mode="live",
                quality_status="whisper",
                quality_model_id="whisper-base",
            ),
            requested_model_id="vosk-big",
            restored=True,
            duration_seconds=1.0,
        )
    )

    details = presenter.state.startup_details
    active, attempted = details.text().split("Attempted change (not applied)")
    assert str(Path("A")) in active
    assert str(Path("B")) in attempted
