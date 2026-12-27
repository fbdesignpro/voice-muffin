# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time

import pytest
from test_quality_command_fallback import fallback_harness
from test_session_quality import config, drain, timed_speech_end, up_spec

from tests.test_grid_runtime import Bindings
from tests.test_grid_runtime import _ticket as grid_ticket
from tests.test_show_controller import _capture, _Enumerator, _Renderer
from tests.test_show_session import _modal_ticket
from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import OpMouseClickAt
from voice_muffin.platform.grid import GridRenderer
from voice_muffin.recognition.model import completed_recognition_ticket
from voice_muffin.runtime.events import QualityCommandFallbackResolved
from voice_muffin.runtime.grid_controller import GridController
from voice_muffin.runtime.session import CommandSession
from voice_muffin.runtime.show_controller import ShowController


@pytest.mark.parametrize("kind", ["show", "grid"])
@pytest.mark.parametrize("mode", ["sticky", "transient"])
@pytest.mark.parametrize("modal_action", [False, True])
def test_quality_fallback_respects_modal_admission(kind, mode, modal_action) -> None:
    app_config = config()
    show = ShowController(
        app_config.show,
        _Enumerator((_capture(2), _capture(2))),
        _Renderer(),
        settle_wait=lambda cancel, timeout: cancel.is_set(),
    )
    grid = GridController(app_config.grid, GridRenderer(Bindings()))
    try:
        specs = (up_spec(), *load_pack_file("config/commands/core.grid_show.yaml").specs)
        with fallback_harness("up", specs=specs) as harness:
            session = CommandSession(
                app_config, specs, harness.backend, quality_manager=harness.manager,
                mixed_text_consumer=harness.consumer, show_controller=show, grid_controller=grid,
                public_event_policy=app_config.debug.sensitive_policy,
            )
            activation = timed_speech_end(f"activate-{kind}-{mode}")
            activated = session.process_speech_end(
                activation,
                completed_recognition_ticket(activation.utterance_id, kind + (" on" if mode == "sticky" else "")),
            )
            assert activated.status == "success"
            drain(session)
            if kind == "show":
                admission = show.current_admission()
                ticket = _modal_ticket(
                    harness.event.utterance_id, routing_mode=f"show_{mode}",
                    routing_generation=admission.routing_generation,
                    general_text=None,
                    constrained_text="one" if modal_action else "[unk]",
                )
                outcome = session.process_speech_end(harness.event, ticket, show_admission=admission)
            else:
                admission = grid.admission()
                spoken = "c c c" if modal_action else "[unk]"
                ticket = grid_ticket(harness.event.utterance_id, admission, None, spoken)
                outcome = session.process_speech_end(harness.event, ticket, grid_admission=admission)
            events = drain(session)

            fallbacks = [event for event in events if isinstance(event, QualityCommandFallbackResolved)]
            assert outcome.status == "success"
            assert not fallbacks
            assert any(isinstance(op, OpMouseClickAt) for op in harness.backend.ops) == modal_action
            assert not harness.consumer.handoffs
    finally:
        assert show.stop(time.monotonic() + 2)
        assert grid.stop(time.monotonic() + 2)
