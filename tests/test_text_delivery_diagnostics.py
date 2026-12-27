# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from tests.test_command_session_m19 import DeterministicLiveBackend, _one, _process
from tests.test_explanation_m24 import _explanation_from_events
from tests.test_mixed_programs import config
from voice_muffin.core.config import ContextConfig
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.gui.logs import build_gui_log_record, curate_log_card
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.keyboard import KeyboardController, SendInputCallable
from voice_muffin.platform.windows.uia import UnavailableUiaCapture
from voice_muffin.runtime.events import MixedTextConsumed, PlanExecuted, RuntimeEvent


@pytest.mark.parametrize(
    ("inserted", "error_code", "status", "termination", "confirmed"),
    (
        (1, 0, "indeterminate", "short_submission", 0),
        (1, 5, "indeterminate", "os_error", 0),
        (2, 0, "partial", "short_submission", 1),
        (0, 5, "failed", "os_error", 0),
    ),
)
def test_windows_delivery_reason_survives_events_and_all_log_views(
    monkeypatch: pytest.MonkeyPatch,
    inserted: int,
    error_code: int,
    status: str,
    termination: str,
    confirmed: int,
) -> None:
    requested: list[int] = []

    def send_input(count: int, records: object, size: int) -> int:
        del records, size
        requested.append(count)
        return inserted if len(requested) == 1 else count

    backend = DeterministicLiveBackend()
    _attach_windows_delivery(monkeypatch, backend, send_input, error_code)

    outcome, events, session, _ = _process(
        "with proximity", backend=backend, diagnostic=True,
    )

    consumed = _one(events, MixedTextConsumed)
    assert outcome.status != "success"
    assert consumed.text_delivery_status == status
    assert consumed.text_utf16_units_total == 14
    assert consumed.text_utf16_units_confirmed == confirmed
    assert not consumed.consumed and not consumed.committed
    assert session.state_store.snapshot().voice_muffin.last_dictation is None
    # An incomplete key pair gets one cleanup release, never a text retry.
    assert requested == ([28, 1] if inserted == 1 else [28])
    _assert_delivery_reason_views(
        events,
        termination,
        f"SendInput inserted {inserted} of 28 text records (error={error_code})",
    )


@pytest.mark.parametrize("boundary", ("windows", "guarded"))
def test_backend_exception_type_and_message_reach_delivery_logs(
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    backend = DeterministicLiveBackend()
    message = 'injected input failure for "with proximity"'

    def raise_error(*args: object, **kwargs: object) -> int:
        del args, kwargs
        raise RuntimeError(message)

    if boundary == "windows":
        windows = _attach_windows_delivery(monkeypatch, backend, raise_error)
    else:
        monkeypatch.setattr(backend, "execute_text", raise_error)

    outcome, events, _, _ = _process(
        "with proximity", backend=backend, diagnostic=True,
    )

    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "partial_failure"
    assert consumed.text_delivery_status == "indeterminate"
    assert consumed.text_utf16_units_confirmed == 0
    details = f"RuntimeError: {message}"
    if boundary == "guarded":
        details = f"guarded_text_backend_exception:{details}"
    else:
        assert windows.poison_record is not None
        assert windows.poison_record.details == details
    _assert_delivery_reason_views(events, "internal_error", details)


@pytest.mark.parametrize("is_password", (False, True, None))
@pytest.mark.parametrize("expose_text", (False, True))
def test_delivery_reason_respects_explicit_text_policy_not_password_signal(
    is_password: bool | None,
    expose_text: bool,
) -> None:
    backend = DeterministicLiveBackend(delivery="indeterminate")
    assert backend.platform_context.focus is not None
    backend.platform_context = replace(
        backend.platform_context,
        focus=replace(backend.platform_context.focus, is_password=is_password),
    )
    app_config = config()
    app_config = replace(
        app_config,
        debug=replace(app_config.debug, allow_sensitive_transcript_text=expose_text),
    )

    outcome, events, _, _ = _process(
        "with proximity", backend=backend, app_config=app_config, diagnostic=True,
    )

    consumed = _one(events, MixedTextConsumed)
    plan = _one(events, PlanExecuted)
    details = "injected indeterminate text delivery"
    assert outcome.status == "partial_failure"
    assert consumed.text_delivery_termination == "internal_error"
    assert consumed.text_delivery_details == (details if expose_text else "")
    assert plan.details == (details if expose_text else "error")
    concise = _explanation_from_events(*events).render_concise()
    assert "termination=internal_error" in concise
    assert (details in " ".join(concise.split())) is expose_text


def test_complete_delivery_keeps_success_output_compact() -> None:
    outcome, events, _, _ = _process("with proximity", diagnostic=True)

    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert consumed.text_delivery_termination == "none"
    assert consumed.text_delivery_details == "deterministic live text delivered"
    explanation = _explanation_from_events(*events)
    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    assert "termination=" not in record.concise_text
    assert consumed.text_delivery_details not in record.concise_text
    card = curate_log_card(record)
    delivery = next(
        line for section in card.sections for line in section.lines
        if line.line_id == "execution.text_delivery"
    )
    assert delivery.sentence == '"with proximity"'


def test_no_text_effect_does_not_invent_a_delivery_reason() -> None:
    outcome, events, _, _ = _process("all caps on", diagnostic=True)

    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert consumed.text_delivery_status == "not_started"
    assert consumed.text_delivery_termination is None
    assert consumed.text_delivery_details == ""
    assert "termination=" not in _explanation_from_events(*events).render_concise()


def _attach_windows_delivery(
    monkeypatch: pytest.MonkeyPatch,
    backend: DeterministicLiveBackend,
    send_input: SendInputCallable,
    error_code: int = 0,
) -> WindowsBackend:
    """Exercise real Windows delivery accounting without native input or focus reads."""
    windows = WindowsBackend(
        keyboard=KeyboardController(
            marker=1, send_input=send_input, get_last_error=lambda: error_code,
        ),
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )
    monkeypatch.setattr(windows, "_preflight", lambda expected, executed, total: None)
    monkeypatch.setattr(backend, "execute_text", windows.execute_text)
    return windows


def _assert_delivery_reason_views(
    events: list[RuntimeEvent],
    termination: str,
    details: str,
) -> None:
    """Check the same unsanitized backend reason reaches events, exports, and GUI cards."""
    consumed = _one(events, MixedTextConsumed)
    plan = _one(events, PlanExecuted)
    assert consumed.text_delivery_termination == termination
    assert consumed.text_delivery_details == details
    assert plan.details == details
    assert f"text_delivery_termination={termination}" in _format_event(consumed)
    assert f"text_delivery_details={details!r}" in _format_event(consumed)
    assert f"details={details}" in _format_event(plan)

    explanation = _explanation_from_events(*events)
    projected = next(
        entry for entry in explanation.entries if entry.code == "effects.mixed_text"
    )
    assert projected.field("delivery_termination") == termination
    assert projected.field("delivery_details") == details
    concise = " ".join(explanation.render_concise().split())
    assert f"termination={termination}" in concise
    assert f"details={json.dumps(details)}" in concise
    assert f"delivery_details={details}" in explanation.render_detailed()
    exported = json.loads(explanation.to_json())
    exported_delivery = next(
        entry for entry in exported["entries"] if entry["code"] == "effects.mixed_text"
    )
    exported_fields = {
        field["name"]: field["value"] for field in exported_delivery["fields"]
    }
    assert exported_fields["delivery_details"] == details
    assert exported_fields["delivery_termination"] == termination

    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    gui_delivery = next(
        line for section in record.explanation.sections for line in section.lines
        if line.line_id == "execution.text_delivery"
    )
    values = {value.key: value.text for value in gui_delivery.values}
    assert values["execution.text_delivery_termination"] == termination
    assert values["execution.text_delivery_details"] == details
    assert f"termination={termination}" in gui_delivery.sentence
    assert f"details={json.dumps(details)}" in gui_delivery.sentence
    card = curate_log_card(record)
    card_delivery = next(
        line for section in card.sections for line in section.lines
        if line.line_id == "execution.text_delivery"
    )
    assert card_delivery.sentence == gui_delivery.sentence
    assert record.concise_text == explanation.render_concise()
