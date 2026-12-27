# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from tests.m136_helpers import SHIPPED_APPLICATIONS
from voice_muffin.applications.effective import ApplicationCatalog, EffectiveApplication
from voice_muffin.applications.model import (
    ApplicationBehaviors,
    ApplicationDefinition,
    ApplicationMatch,
)
from voice_muffin.commands.model import ProgramExecutionIdentity
from voice_muffin.context.model import (
    CapabilityReport,
    ContextCaptureReceipt,
    ContextQuality,
    ContextSnapshot,
    DocumentContext,
    ElementRef,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    SyntaxContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.insertion.context_view import (
    EndpointFinalContext,
    build_final_context,
)
from voice_muffin.insertion.model import NO_APPLICATION_TYPING
from voice_muffin.insertion.policy import (
    InsertionPolicyResolver,
    insertion_policy_from_data,
    load_default_insertion_policy,
)
from voice_muffin.platform.base import CaptureGroup


def test_shipped_policy_is_ordered_data_and_specific_rule_wins() -> None:
    configuration = load_default_insertion_policy()
    resolver = InsertionPolicyResolver(configuration)

    markdown = resolver.resolve(
        endpoint_final(app="code", document_language="markdown"),
        configuration_generation="generation",
        applications=NO_APPLICATION_TYPING,
    )
    code = resolver.resolve(
        endpoint_final(app="code", document_language="python"),
        configuration_generation="generation",
        applications=NO_APPLICATION_TYPING,
    )
    terminal = resolver.resolve(
        endpoint_final(app="WindowSTerminal.exe"),
        configuration_generation="generation",
        applications=SHIPPED_APPLICATIONS,
    )

    assert tuple(rule.id for rule in configuration.rules) == (
        "markdown-in-code-editor",
    )
    assert markdown.name == "smart"
    assert markdown.matched_rule_id == "markdown-in-code-editor"
    assert markdown.source == "endpoint"
    assert code.name == "smart"
    assert code.matched_rule_id is None
    assert code.source == "configured_default"
    # Program-wide typing is an application entry's, honored as authored.
    entry = SHIPPED_APPLICATIONS.entry("windows_terminal")
    assert entry is not None
    assert terminal.name == entry.definition.behaviors.typing
    assert terminal.matched_rule_id is None
    assert (terminal.source, terminal.matched_application_id) == (
        "application", "windows_terminal",
    )
    assert terminal.preserves_intrinsic_payload_characters


def test_configured_default_has_visible_privacy_safe_fallback() -> None:
    resolver = InsertionPolicyResolver(load_default_insertion_policy())
    prose = resolver.resolve(
        endpoint_final(app="notepad"),
        configuration_generation="generation",
        applications=NO_APPLICATION_TYPING,
    )
    missing_app = resolver.resolve(
        endpoint_final(
            app="notepad",
            quality=ContextQuality(
                unavailable_fields=("windows.active_app",)
            ),
        ),
        configuration_generation="generation",
        applications=NO_APPLICATION_TYPING,
    )

    assert prose.name == "smart"
    assert prose.source == "configured_default"
    assert prose.fallback_reason == "no_rule_matched"
    assert prose.allows_boundary_inference
    assert missing_app.name == "smart"
    assert missing_app.fallback_reason == "predicate_inputs_unavailable:app"
    assert "notepad" not in repr(missing_app.evaluations)


@pytest.mark.parametrize(
    "raw,error",
    [
        (
            {
                "schema_version": 1,
                "default": "smart",
                "rules": [
                    {
                        "id": "bad",
                        "when": {"window_title": "private title"},
                        "use": "exact",
                    }
                ],
            },
            "unknown predicate",
        ),
        (
            {
                "schema_version": 1,
                "default": "smart",
                "rules": [
                    {"id": "same", "when": {"app": "a"}, "use": "exact"},
                    {"id": "same", "when": {"app": "b"}, "use": "smart"},
                ],
            },
            "duplicate",
        ),
        (
            {
                "schema_version": 1,
                "default": "smart",
                "rules": [{"id": "empty", "when": {}, "use": "exact"}],
            },
            "must not be empty",
        ),
        (
            {
                "schema_version": 1,
                "default": "adaptive",
                "rules": [],
            },
            "smart or exact",
        ),
        (
            {
                "schema_version": 1,
                "default": "smart",
                "rules": [
                    {
                        "id": "a" * 65,
                        "when": {"app": "code"},
                        "use": "exact",
                    }
                ],
            },
            "stable and nonempty",
        ),
    ],
)
def test_policy_loader_rejects_unbounded_or_ambiguous_data(
    raw: dict[str, Any],
    error: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=error):
        insertion_policy_from_data(raw)


def test_policy_models_are_frozen_and_payload_cannot_influence_resolution() -> None:
    final = endpoint_final(app="code", document_language="python")
    resolver = InsertionPolicyResolver(load_default_insertion_policy())
    first = resolver.resolve(
        final,
        configuration_generation="generation",
        applications=NO_APPLICATION_TYPING,
    )
    second = resolver.resolve(
        final,
        configuration_generation="generation",
        applications=NO_APPLICATION_TYPING,
    )

    assert first == second
    assert first.resolution_id == second.resolution_id
    assert not hasattr(first, "payload")
    with pytest.raises(FrozenInstanceError):
        first.name = "smart"  # type: ignore[misc]


def endpoint_final(
    *,
    app: str,
    document_language: str | None = "plaintext",
    quality: ContextQuality = ContextQuality(),
) -> EndpointFinalContext:
    identity = program_identity()
    window = WindowRef("test", "window")
    groups = frozenset(CaptureGroup)
    snapshot = ContextSnapshot(
        snapshot_id=identity.endpoint_context_id,
        utterance_id=identity.utterance_id,
        environment_generation=identity.endpoint_generation,
        windows=WindowCatalog(
            active_window=window,
            windows=(
                WindowInfo(
                    window,
                    app_name=app,
                    is_active=True,
                    is_visible=True,
                ),
            ),
        ),
        focus=FocusContext(
            element_ref=ElementRef("test", "focus"),
            role="edit",
            is_editable=True,
            is_password=False,
            owner_window=window,
        ),
        selection=SelectionContext(is_collapsed=True),
        document=(
            None
            if document_language is None
            else DocumentContext(
                uri="file:///redacted",
                language_id=document_language,
            )
        ),
        surrounding_text=SurroundingTextContext(
            before="",
            after="",
            before_edge="document_edge",
            after_edge="document_edge",
        ),
        syntax=SyntaxContext(programming_language=document_language),
        capabilities=CapabilityReport(
            can_list_windows=True,
            can_get_focused_element=True,
            can_get_selection_text=True,
            can_get_full_document_text=True,
            can_get_surrounding_text=True,
            can_get_syntax_scope=True,
        ),
        quality=quality,
    )
    receipt = ContextCaptureReceipt(
        snapshot_id=snapshot.snapshot_id,
        environment_generation=snapshot.environment_generation,
        requested_groups=groups,
        obtained_groups=groups,
        foreground_consistent=True,
        active_window=window,
    )
    final = build_final_context(
        identity,
        snapshot,
        receipt,
        had_preceding_effects=False,
    )
    assert isinstance(final, EndpointFinalContext)
    return final


def program_identity() -> ProgramExecutionIdentity:
    return ProgramExecutionIdentity(
        utterance_id="m17",
        program_id="m17:program",
        candidate_id="candidate",
        program_source="general",
        endpoint_context_id="endpoint",
        endpoint_generation=7,
    )


def _typing(
    *entries: tuple[str, str, str], note: str = ""
) -> ApplicationCatalog:
    """Application entries matched by program: (id, program, typing)."""

    return ApplicationCatalog(tuple(
        EffectiveApplication(
            ApplicationDefinition(
                entry_id, entry_id.title(), ApplicationMatch(programs=(program,)),
                ApplicationBehaviors(typing=typing),  # type: ignore[arg-type]
                note,
            ),
            builtin=False,
        )
        for entry_id, program, typing in entries
    ))


def test_application_typing_comes_after_rules_and_before_the_default() -> None:
    resolver = InsertionPolicyResolver(load_default_insertion_policy())
    code = _typing(("vscode", "code", "exact"))

    def resolve(final: EndpointFinalContext, applications: ApplicationCatalog) -> Any:
        return resolver.resolve(
            final, configuration_generation="generation", applications=applications
        )

    # A rule with more keys is more specific than a whole program.
    markdown = resolve(endpoint_final(app="code", document_language="markdown"), code)
    python = resolve(endpoint_final(app="code", document_language="python"), code)
    notepad = resolve(endpoint_final(app="notepad"), code)

    assert (markdown.name, markdown.matched_rule_id, markdown.matched_application_id) == (
        "smart", "markdown-in-code-editor", None,
    )
    assert (python.name, python.source, python.matched_application_id) == (
        "exact", "application", "vscode",
    )
    assert python.matched_application_label == "Vscode"
    assert python.fallback_reason is None
    assert (notepad.source, notepad.fallback_reason) == ("configured_default", "no_rule_matched")
    # An entry without a preference leaves the decision to the default.
    undecided = resolve(
        endpoint_final(app="code", document_language="python"),
        _typing(("vscode", "code", "default")),
    )
    assert undecided.source == "configured_default"


def test_without_app_evidence_no_application_decides() -> None:
    resolver = InsertionPolicyResolver(load_default_insertion_policy())
    policy = resolver.resolve(
        endpoint_final(
            app="code",
            quality=ContextQuality(unavailable_fields=("windows.active_app",)),
        ),
        configuration_generation="generation",
        applications=_typing(("vscode", "code", "exact")),
    )

    assert (policy.name, policy.source) == ("smart", "configured_default")


def test_an_application_decision_is_identified_by_the_entries_typing_only() -> None:
    resolver = InsertionPolicyResolver(load_default_insertion_policy())
    final = endpoint_final(app="code", document_language="python")

    def identity(applications: ApplicationCatalog) -> str:
        return resolver.resolve(
            final, configuration_generation="generation", applications=applications
        ).resolution_id

    exact = identity(_typing(("vscode", "code", "exact")))
    noted = identity(_typing(("vscode", "code", "exact"), note="Exact for code."))
    widened = identity(_typing(("vscode", "code", "exact"), ("term", "wt", "exact")))

    assert exact == noted != widened
