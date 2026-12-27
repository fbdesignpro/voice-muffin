# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M133B: what the shared manager framework gained for a second apply-scoped manager."""

from __future__ import annotations

from types import MappingProxyType

from voice_muffin.commands.store import CommandValidationError
from voice_muffin.gui.manager.core import EditorTab
from voice_muffin.gui.manager.problem_model import ApplySubject, apply_problems
from voice_muffin.gui.manager.problems import PUNCTUATION_APPLY

SUBJECT = ApplySubject(
    tab="things",
    failed_title="Things could not be applied",
    failed_effect="They are saved.",
    footer="Things: saved, not active yet.",
)


def test_apply_problems_use_the_managers_own_words() -> None:
    (failed,) = apply_problems("error", "broken", SUBJECT)

    assert (failed.tab, failed.title, failed.detail, failed.actions[0].id) == (
        "things", "Things could not be applied", "broken", "apply"
    )
    # Saved edits waiting for Apply are the user's own doing, not a problem.
    assert apply_problems("unapplied", "", SUBJECT) == []
    assert apply_problems("none", "", SUBJECT) == []
    assert apply_problems("applying", "", SUBJECT) == []
    # The Vocabulary manager keeps its punctuation wording.
    assert PUNCTUATION_APPLY.tab == "punctuation"


def test_an_error_that_names_its_fields_is_believed() -> None:
    class Tab(EditorTab[object]):
        field_words = MappingProxyType({"spoken": ("phrase",)})

    error = CommandValidationError(())
    error.fields = ("actions",)

    assert Tab().error_fields_of(error, "a phrase problem") == ("actions",)
    assert Tab().error_fields_of(ValueError("bad phrase"), "bad phrase") == ("spoken",)
