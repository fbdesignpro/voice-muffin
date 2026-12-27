# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared fixtures for the M136 applications tests."""

from __future__ import annotations

from voice_muffin.applications.catalog import load_default_application_catalog
from voice_muffin.applications.effective import ApplicationCatalog
from voice_muffin.context.app_rules import AppContextRule

# The shipped entries as a fresh install has them, with no change of the user's.
SHIPPED_APPLICATIONS = ApplicationCatalog.from_builtin(load_default_application_catalog())


def shipped_app_rules() -> tuple[AppContextRule, ...]:
    return SHIPPED_APPLICATIONS.rules


def no_app_rules() -> tuple[AppContextRule, ...]:
    return ()
