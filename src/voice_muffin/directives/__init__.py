# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Validated directive recognition, effects, matching, and state proposals."""

# ruff: noqa: F401

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from voice_muffin.directives.catalog import (
        DEFAULT_DIRECTIVE_CATALOG_PATH,
        DirectiveCatalog,
        DirectiveCatalogIdentity,
        DirectiveEffect,
        DirectiveEffectSpec,
        SetLiteralNextEffect,
        SetNextNumberStyleEffect,
        SetNextTokenCaseEffect,
        SetPersistentCapsEffect,
        SuppressNextBoundaryEffect,
        directive_catalog_from_data,
        load_default_directive_catalog,
        load_directive_catalog,
    )
    from voice_muffin.directives.interpreter import (
        AppliedDirectiveTransition,
        DirectiveHandoffForm,
        DirectiveStateInterpreter,
        DirectiveTransitionProposal,
        DirectiveTransitionRequest,
    )
    from voice_muffin.directives.matcher import (
        DirectiveChainMatch,
        DirectiveMatcher,
        directive_command_collisions,
        validate_directive_command_collisions,
        validate_directive_recognition_ambiguity,
    )
    from voice_muffin.directives.model import (
        DirectiveHomophone,
        DirectiveLifetime,
        DirectiveSpec,
        DirectiveStep,
    )


_EXPORT_MODULES = {
    "AppliedDirectiveTransition": "voice_muffin.directives.interpreter",
    "DEFAULT_DIRECTIVE_CATALOG_PATH": "voice_muffin.directives.catalog",
    "DirectiveCatalog": "voice_muffin.directives.catalog",
    "DirectiveCatalogIdentity": "voice_muffin.directives.catalog",
    "DirectiveChainMatch": "voice_muffin.directives.matcher",
    "DirectiveEffect": "voice_muffin.directives.catalog",
    "DirectiveEffectSpec": "voice_muffin.directives.catalog",
    "SetLiteralNextEffect": "voice_muffin.directives.catalog",
    "SetNextNumberStyleEffect": "voice_muffin.directives.catalog",
    "SetNextTokenCaseEffect": "voice_muffin.directives.catalog",
    "DirectiveHandoffForm": "voice_muffin.directives.interpreter",
    "DirectiveHomophone": "voice_muffin.directives.model",
    "DirectiveLifetime": "voice_muffin.directives.model",
    "DirectiveMatcher": "voice_muffin.directives.matcher",
    "DirectiveSpec": "voice_muffin.directives.model",
    "DirectiveStateInterpreter": "voice_muffin.directives.interpreter",
    "DirectiveStep": "voice_muffin.directives.model",
    "DirectiveTransitionProposal": "voice_muffin.directives.interpreter",
    "DirectiveTransitionRequest": "voice_muffin.directives.interpreter",
    "SetPersistentCapsEffect": "voice_muffin.directives.catalog",
    "SuppressNextBoundaryEffect": "voice_muffin.directives.catalog",
    "directive_catalog_from_data": "voice_muffin.directives.catalog",
    "directive_command_collisions": "voice_muffin.directives.matcher",
    "load_default_directive_catalog": "voice_muffin.directives.catalog",
    "load_directive_catalog": "voice_muffin.directives.catalog",
    "validate_directive_command_collisions": "voice_muffin.directives.matcher",
    "validate_directive_recognition_ambiguity": "voice_muffin.directives.matcher",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
