# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from voice_muffin.core.config import ActionsConfig, ContextConfig, ShowConfig
from voice_muffin.platform.base import PlatformBackend
from voice_muffin.platform.dryrun import DryRunBackend

if TYPE_CHECKING:
    from rich.console import Console

    from voice_muffin.platform.windows.executor import HookSourceFactory


def create_platform_backend(
    *,
    live: bool,
    context_config: ContextConfig,
    actions_config: ActionsConfig,
    console: Console | None = None,
    show_config: ShowConfig | None = None,
    key_down_observer: Callable[[int], None] | None = None,
    hook_source_factory: HookSourceFactory | None = None,
) -> PlatformBackend:
    """Construct the one retained production backend for an entry point."""

    if not live:
        return DryRunBackend(
            console=console,
            context_config=context_config,
            actions_config=actions_config,
        )

    from voice_muffin.platform.windows.executor import _PROCESS_EFFECT_AUTHORITY, WindowsBackend

    if show_config is None:
        return WindowsBackend(
            context_config=context_config,
            actions_config=actions_config,
            key_down_observer=key_down_observer,
            hook_source_factory=hook_source_factory,
            # App-owned monitoring must retain the process-wide cleanup poison latch.
            effect_authority=_PROCESS_EFFECT_AUTHORITY,
        )
    return WindowsBackend(
        context_config=context_config,
        actions_config=actions_config,
        show_config=show_config,
        key_down_observer=key_down_observer,
        hook_source_factory=hook_source_factory,
        effect_authority=_PROCESS_EFFECT_AUTHORITY,
    )


__all__ = ["create_platform_backend"]
