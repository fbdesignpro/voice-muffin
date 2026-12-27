# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from voice_muffin.core.config import (
    ContextConfig,
    ContextStatusConfig,
    load_config,
    locate_default_config,
)


def _write_context(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(f"[context]\n{body}\n", encoding="utf-8")
    return path


def test_context_omitted_settings_use_fallbacks(tmp_path: Path) -> None:
    assert load_config(_write_context(tmp_path, "")).context == ContextConfig()


def test_shipped_context_config_honors_authored_preferences() -> None:
    # Shipped tuning may override the fallback used when settings are omitted.
    with locate_default_config().open("rb") as handle:
        authored_context = tomllib.load(handle).get("context", {})

    assert load_config().context == ContextConfig(**authored_context)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("capture_timeout_ms = 0", "capture_timeout_ms must be positive"),
        ("max_capture_threads = 0", "max_capture_threads must be positive"),
        ("uia_call_timeout_ms = 0", "uia_call_timeout_ms must be positive"),
        ("selection_max_chars = -1", "selection_max_chars must be non-negative"),
        ("retry_yield_ms = -1", "retry_yield_ms must be non-negative"),
        ("recent_actions_history = -1", "recent_actions_history must be non-negative"),
        ("enabled = 1", "enabled must be a boolean"),
    ],
)
def test_context_bound_and_boolean_validation(
    tmp_path: Path,
    body: str,
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        load_config(_write_context(tmp_path, body))


def test_zero_is_allowed_for_optional_bounded_content(tmp_path: Path) -> None:
    config = load_config(
        _write_context(
            tmp_path,
            "max_prefetch_age_ms = 0\n"
            "selection_max_chars = 0\n"
            "surrounding_before_chars = 0\n"
            "surrounding_after_chars = 0\n"
            "full_document_max_chars = 0\n"
            "value_preview_max_chars = 0\n"
            "retry_yield_ms = 0\n"
            "recent_actions_history = 0",
        )
    ).context

    assert config.max_prefetch_age_ms == 0
    assert config.recent_actions_history == 0


def test_uia_timeout_cannot_exceed_capture_timeout(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="less than or equal"):
        load_config(
            _write_context(
                tmp_path,
                "capture_timeout_ms = 100\nuia_call_timeout_ms = 101",
            )
        )


def test_retry_yield_plus_call_budget_cannot_exceed_capture_timeout(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="retry_yield_ms plus"):
        load_config(
            _write_context(
                tmp_path,
                "capture_timeout_ms = 400\n"
                "uia_call_timeout_ms = 150\n"
                "retry_yield_ms = 251",
            )
        )


def _write_context_status(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(f"[context_status]\n{body}\n", encoding="utf-8")
    return path


def test_context_status_omitted_settings_use_fallbacks(tmp_path: Path) -> None:
    assert load_config(_write_context_status(tmp_path, "")).context_status == (
        ContextStatusConfig()
    )


def test_shipped_context_status_config_honors_authored_preferences() -> None:
    with locate_default_config().open("rb") as handle:
        authored = tomllib.load(handle).get("context_status", {})

    assert load_config().context_status == ContextStatusConfig(**authored)


def test_context_status_explicit_values_load(tmp_path: Path) -> None:
    config = load_config(
        _write_context_status(tmp_path, "enabled = false\nstale_after_s = 2.5")
    ).context_status

    assert (config.enabled, config.stale_after_s) == (False, 2.5)


def test_context_status_sampling_keys_load(tmp_path: Path) -> None:
    config = load_config(
        _write_context_status(
            tmp_path,
            "sampling = true\npoll_interval_ms = 100\nsettle_ms = 500\n"
            "heartbeat_s = 3.5\ncapture_timeout_ms = 250\nslow_window_ms = 80\n"
            "backoff_reset_s = 30",
        )
    ).context_status

    assert config.sampling is True
    assert (config.poll_interval_ms, config.settle_ms, config.capture_timeout_ms) == (
        100,
        500,
        250,
    )
    assert (config.heartbeat_s, config.slow_window_ms, config.backoff_reset_s) == (
        3.5,
        80,
        30,
    )


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("enabled = 1", "enabled must be a boolean"),
        ("sampling = 1", "sampling must be a boolean"),
        ("stale_after_s = -1", "stale_after_s must be non-negative"),
        ('stale_after_s = "30"', "stale_after_s must be a number"),
        ("poll_interval_ms = 0", "poll_interval_ms must be positive"),
        ("settle_ms = -5", "settle_ms must be positive"),
        ("settle_ms = 2.5", "settle_ms must be an integer"),
        ("heartbeat_s = 0", "heartbeat_s must be positive"),
        ('heartbeat_s = "15"', "heartbeat_s must be a number"),
        ("capture_timeout_ms = 0", "capture_timeout_ms must be positive"),
        ("slow_window_ms = 0", "slow_window_ms must be positive"),
        ("backoff_reset_s = -1", "backoff_reset_s must be positive"),
        ("unknown_key = true", "unexpected keyword"),
    ],
)
def test_context_status_validation(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        load_config(_write_context_status(tmp_path, body))


def test_speculation_requires_a_fallback_capture_slot(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        load_config(_write_context(tmp_path, "speculative = true\nmax_capture_threads = 1"))

    config = load_config(
        _write_context(tmp_path, "speculative = false\nmax_capture_threads = 1")
    )
    assert config.context.max_capture_threads == 1
