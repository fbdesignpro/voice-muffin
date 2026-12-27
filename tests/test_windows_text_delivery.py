# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time

from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    OpText,
)
from voice_muffin.context.model import WindowRef
from voice_muffin.core.config import ActionsConfig, ContextConfig
from voice_muffin.platform.base import EffectEvidence
from voice_muffin.platform.effects import EffectAuthority
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.keyboard import (
    INPUT,
    INPUT_KEYBOARD,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    VK_RETURN,
    KeyboardController,
)
from voice_muffin.platform.windows.uia import UnavailableUiaCapture


def test_utf16_chunks_never_split_a_supplementary_scalar() -> None:
    requested: list[int] = []

    def insert_all(count: int, records: object, size: int) -> int:
        del records, size
        requested.append(count)
        return count

    keyboard = KeyboardController(marker=1, send_input=insert_all)

    result = keyboard.deliver_text(
        "a😀b",
        cancel=None,
        deadline_monotonic=1.0,
        chunk_utf16_units=2,
        monotonic=lambda: 0.0,
    )

    assert result.status == "complete"
    assert result.utf16_units_total == 4
    assert result.utf16_units_confirmed == 4
    assert result.submission_batches == 3
    assert requested == [2, 4, 2]


def test_embedded_line_feed_is_delivered_as_an_enter_key_tap() -> None:
    """An embedded `\\n` must be a real VK_RETURN, not a Unicode packet.

    The spoken `new line` entry outputs a line feed and relies entirely on this
    conversion for its promised semantics: whatever Enter does in the target
    (accept autocomplete, auto-indent, send a chat message) is what an embedded
    break does. A Unicode packet carrying 0x0A would silently behave
    differently per application.
    """

    submitted: list[INPUT] = []

    def capture(count: int, records: object, size: int) -> int:
        del size
        submitted.extend(tuple(records)[:count])  # type: ignore[arg-type]
        return count

    keyboard = KeyboardController(marker=1, send_input=capture)

    result = keyboard.deliver_text(
        "a\nb",
        cancel=None,
        deadline_monotonic=1.0,
        chunk_utf16_units=64,
        monotonic=lambda: 0.0,
    )

    assert result.status == "complete"
    # The line feed counts as exactly one UTF-16 unit of progress.
    assert result.utf16_units_total == 3
    assert result.utf16_units_confirmed == 3

    keyboard_records = [
        record.union.ki for record in submitted if record.type == INPUT_KEYBOARD
    ]
    return_records = [
        record for record in keyboard_records if record.wVk == VK_RETURN
    ]
    assert len(return_records) == 2
    assert not any(record.dwFlags & KEYEVENTF_UNICODE for record in return_records)
    assert [bool(record.dwFlags & KEYEVENTF_KEYUP) for record in return_records] == [
        False,
        True,
    ]
    # The surrounding characters still travel as Unicode packets.
    assert sum(
        1 for record in keyboard_records if record.dwFlags & KEYEVENTF_UNICODE
    ) == 4


def test_carriage_return_pairs_collapse_to_one_enter_tap() -> None:
    submitted: list[INPUT] = []

    def capture(count: int, records: object, size: int) -> int:
        del size
        submitted.extend(tuple(records)[:count])  # type: ignore[arg-type]
        return count

    keyboard = KeyboardController(marker=1, send_input=capture)

    result = keyboard.deliver_text(
        "a\r\nb",
        cancel=None,
        deadline_monotonic=1.0,
        chunk_utf16_units=64,
        monotonic=lambda: 0.0,
    )

    assert result.status == "complete"
    # CRLF is two UTF-16 units of source text but one keystroke.
    assert result.utf16_units_total == 4
    assert result.utf16_units_confirmed == 4
    assert (
        sum(
            1
            for record in submitted
            if record.type == INPUT_KEYBOARD and record.union.ki.wVk == VK_RETURN
        )
        == 2
    )


def test_cancellation_after_a_confirmed_batch_reports_partial_without_retry() -> None:
    cancel = threading.Event()
    calls = 0

    def cancel_after_first(count: int, records: object, size: int) -> int:
        nonlocal calls
        del records, size
        calls += 1
        cancel.set()
        return count

    keyboard = KeyboardController(marker=1, send_input=cancel_after_first)

    result = keyboard.deliver_text(
        "abc",
        cancel=cancel,
        deadline_monotonic=1.0,
        chunk_utf16_units=1,
        monotonic=lambda: 0.0,
    )

    assert result.status == "partial"
    assert result.termination == "cancelled"
    assert result.utf16_units_confirmed == 1
    assert result.submission_batches == 1
    assert calls == 1


def test_one_absolute_deadline_is_rechecked_between_confirmed_batches() -> None:
    clock = iter((0.0, 2.0))
    calls = 0

    def insert_all(count: int, records: object, size: int) -> int:
        nonlocal calls
        del records, size
        calls += 1
        return count

    keyboard = KeyboardController(marker=1, send_input=insert_all)

    result = keyboard.deliver_text(
        "ab",
        cancel=None,
        deadline_monotonic=1.0,
        chunk_utf16_units=1,
        monotonic=lambda: next(clock),
    )

    assert result.status == "partial"
    assert result.termination == "timeout"
    assert result.utf16_units_confirmed == 1
    assert result.submission_batches == 1
    assert calls == 1


def test_short_submission_preserves_only_the_aligned_confirmed_floor() -> None:
    calls = 0

    def insert_one_scalar(count: int, records: object, size: int) -> int:
        nonlocal calls
        del records, size
        calls += 1
        assert count == 4
        return 2

    keyboard = KeyboardController(marker=1, send_input=insert_one_scalar)

    result = keyboard.deliver_text(
        "ab",
        cancel=None,
        deadline_monotonic=1.0,
        chunk_utf16_units=2,
        monotonic=lambda: 0.0,
    )

    assert result.status == "partial"
    assert result.termination == "short_submission"
    assert result.utf16_units_confirmed == 1
    assert result.submission_batches == 1
    assert calls == 1


def test_zero_record_later_batch_preserves_prior_confirmed_progress() -> None:
    calls = 0

    def fail_second(count: int, records: object, size: int) -> int:
        nonlocal calls
        del records, size
        calls += 1
        return count if calls == 1 else 0

    keyboard = KeyboardController(marker=1, send_input=fail_second)

    result = keyboard.deliver_text(
        "ab",
        cancel=None,
        deadline_monotonic=1.0,
        chunk_utf16_units=1,
        monotonic=lambda: 0.0,
    )

    assert result.status == "partial"
    assert result.termination == "short_submission"
    assert result.utf16_units_confirmed == 1
    assert result.submission_batches == 2
    assert calls == 2


def test_ordinary_op_text_uses_bounded_progress_delivery() -> None:
    cancel = threading.Event()
    requested: list[int] = []

    def cancel_after_first(count: int, records: object, size: int) -> int:
        del records, size
        requested.append(count)
        cancel.set()
        return count

    keyboard = KeyboardController(marker=1, send_input=cancel_after_first)
    backend = WindowsBackend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        actions_config=ActionsConfig(text_cancel_chunk_utf16_units=1),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )
    plan = ActionPlan(
        plan_id="ordinary-text",
        ops=(OpText("ab"),),
        source_utterance_id="utt",
        risk="low",
    )

    result = backend.execute(plan, cancel=cancel)

    assert result.status == "interrupted"
    assert result.executed_ops == 1
    assert result.total_ops == 1
    assert result.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert requested == [2]


def test_guarded_windows_text_rechecks_neutrality_inside_effect_authority() -> None:
    calls = 0

    def insert_all(count: int, records: object, size: int) -> int:
        nonlocal calls
        del records, size
        calls += 1
        return count

    keyboard = KeyboardController(marker=1, send_input=insert_all)
    backend = WindowsBackend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        effect_authority=EffectAuthority(),
    )
    keyboard.modifier_down("shift")
    plan = ActionPlan(
        plan_id="guarded-text",
        ops=(OpText("a"),),
        source_utterance_id="utt",
        risk="low",
        preconditions=ActionPreconditions(
            expected_active_window=WindowRef(
                backend="windows",
                opaque_id="target",
            )
        ),
    )

    result = backend.execute_text(
        plan,
        cancel=None,
        deadline_monotonic=time.monotonic() + 1.0,
        chunk_utf16_units=1,
    )

    assert result.status == "failed"
    assert result.utf16_units_confirmed == 0
    assert result.platform_result.executed_ops == 0
    # The code leads the details so classification works; held keys follow it.
    assert result.platform_result.details == "modifiers_not_neutral; held=shift"
    assert calls == 1


def test_guarded_windows_text_deadline_bounds_effect_authority_wait() -> None:
    authority = EffectAuthority()
    assert authority.acquire()
    keyboard = KeyboardController(
        marker=1,
        send_input=lambda count, records, size: count,
    )
    backend = WindowsBackend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        effect_authority=authority,
    )
    plan = ActionPlan(
        plan_id="guarded-text-timeout",
        ops=(OpText("a"),),
        source_utterance_id="utt",
        risk="low",
        preconditions=ActionPreconditions(
            expected_active_window=WindowRef(
                backend="windows",
                opaque_id="target",
            )
        ),
    )
    try:
        started = time.monotonic()
        result = backend.execute_text(
            plan,
            cancel=None,
            deadline_monotonic=started + 0.02,
            chunk_utf16_units=1,
        )
        elapsed = time.monotonic() - started
    finally:
        authority.release()

    assert result.status == "timeout"
    assert result.utf16_units_confirmed == 0
    assert result.submission_batches == 0
    assert elapsed < 0.5
