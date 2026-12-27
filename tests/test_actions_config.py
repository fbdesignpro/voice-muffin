# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import tomllib
from pathlib import Path

import pytest

from voice_muffin.core.config import ActionsConfig, load_config, locate_default_config


def test_actions_omitted_settings_use_fallbacks(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("", encoding="utf-8")

    assert load_config(path).actions == ActionsConfig()


def test_shipped_actions_config_honors_authored_preferences() -> None:
    # Shipped tuning may override the fallback used when settings are omitted.
    with locate_default_config().open("rb") as handle:
        authored_actions = tomllib.load(handle).get("actions", {})

    assert load_config().actions == ActionsConfig(**authored_actions)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("semantic_timeout_ms = 0", "semantic_timeout_ms must be positive"),
        ("activation_confirm_ms = -1", "activation_confirm_ms must be positive"),
        (
            "program_step_delay_ms = -1",
            "program_step_delay_ms must be non-negative",
        ),
        (
            "program_step_delay_ms = false",
            "program_step_delay_ms must be an integer",
        ),
        ("target_context_chars = false", "target_context_chars must be an integer"),
        (
            "semantic_keyboard_max_steps = 0",
            "semantic_keyboard_max_steps must be positive",
        ),
        (
            "text_effect_timeout_ms = 0",
            "text_effect_timeout_ms must be positive",
        ),
        (
            "max_live_text_utf16_units = 65537",
            "max_live_text_utf16_units exceeds the reviewed maximum",
        ),
        (
            "max_live_text_utf16_units = 8\ntext_cancel_chunk_utf16_units = 9",
            "text_cancel_chunk_utf16_units must not exceed",
        ),
        (
            'semantic_text_strategy = "search_dialog"',
            "semantic_text_strategy must be one of",
        ),
        (
            "wheel_notch_interval_ms = -1",
            "wheel_notch_interval_ms must be non-negative",
        ),
        (
            "wheel_notch_interval_ms = 2.5",
            "wheel_notch_interval_ms must be an integer",
        ),
    ],
)
def test_actions_values_are_validated(
    tmp_path: Path,
    body: str,
    message: str,
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[actions]\n{body}\n", encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=message):
        load_config(path)


def test_uia_call_timeout_cannot_exceed_semantic_timeout(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        """
[context]
uia_call_timeout_ms = 151

[actions]
semantic_timeout_ms = 150
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="actions.semantic_timeout_ms"):
        load_config(path)
