# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from voice_muffin.applications.catalog import load_default_application_catalog
from voice_muffin.applications.effective import ApplicationCatalog
from voice_muffin.context.app_rules import (
    DOCS_A11Y_OK_HINT_ID,
    DOCS_A11Y_UNVERIFIED_EMPTY_HINT_ID,
    DOCS_DEGRADED_HINT_ID,
    DOCS_DEGRADED_RULE_ID,
    DOCS_SCREEN_READER_OFF_HINT_ID,
    GRID_CELL_ENTRY_RULE_ID,
    GRIDCELL_FRESH_ENTRY_HINT_ID,
    GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
    AppContextRule,
    ContextAdjudication,
    adjudicate_snapshot,
)
from voice_muffin.context.model import (
    ContextHint,
    ContextQuality,
    DocumentContext,
    ElementRef,
    FocusContext,
    PlatformContext,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.platform.base import CaptureGroup, PlatformContextSnapshot

# The shipped entries decide where the detectors run, as in a fresh install.
_BUILTIN = ApplicationCatalog.from_builtin(load_default_application_catalog())



def adjudicate(platform: PlatformContextSnapshot) -> PlatformContextSnapshot:
    return adjudicate_snapshot(platform, _BUILTIN.rules)


def _credited(hint: ContextHint, application_id: str) -> ContextHint:
    """The hint as the shipped entry stamps it; only a warning carries the note."""

    entry = _BUILTIN.entry(application_id)
    assert entry is not None
    note = entry.definition.note if hint.severity == "warning" else ""
    return replace(
        hint,
        application_id=application_id,
        application_label=entry.definition.label,
        application_note=note,
    )


_SHELL_TEXT = "Document content\n￼\n￼\n￼\nBanner hidden \n￼\nBraille support enabled\n￼"


def _snapshot(
    *,
    app_name: str = "chrome",
    title: str = "ProdCom - Google Docs - Google Chrome",
    full_text: str | None = _SHELL_TEXT,
    document: DocumentContext | None = None,
    active: bool = True,
    quality: ContextQuality | None = None,
    focus: FocusContext | None = None,
    text_attempted: bool = True,
) -> PlatformContextSnapshot:
    ref = WindowRef("windows", "1:2:3")
    info = WindowInfo(ref, title=title, app_name=app_name)
    if document is None and full_text is not None:
        document = DocumentContext(full_text=full_text, full_text_available=True)
    return PlatformContextSnapshot(
        windows=WindowCatalog(
            active_window=ref if active else None,
            windows=(info,),
        ),
        focus=focus,
        selection=SelectionContext(text="shell", is_collapsed=False),
        document=document,
        surrounding_text=SurroundingTextContext(before="Banner hidden "),
        quality=quality if quality is not None else ContextQuality(),
        obtained_groups=frozenset({CaptureGroup.TEXT}) if text_attempted else frozenset(),
    )


def _sheets_snapshot(
    *,
    app_name: str = "chrome",
    title: str = "Budget - Google Sheets - Google Chrome",
    backend: str = "windows",
    role: str = "data_item (50029)",
    editable: bool | None = False,
    password: bool | None = False,
    owner_matches: bool = True,
    foreground_consistent: bool = True,
) -> PlatformContextSnapshot:
    active = WindowRef("windows", "active")
    owner = active if owner_matches else WindowRef("windows", "other")
    return PlatformContextSnapshot(
        platform=PlatformContext(backend=backend),
        windows=WindowCatalog(
            active_window=active,
            windows=(WindowInfo(active, title=title, app_name=app_name),),
        ),
        focus=FocusContext(
            element_ref=ElementRef("windows", "cell"),
            role=role,
            name="B4",
            value_preview="",
            is_editable=editable,
            is_password=password,
            owner_window=owner,
        ),
        foreground_consistent=foreground_consistent,
    )


def test_docs_shell_capture_is_suppressed_with_hint() -> None:
    result = adjudicate(_snapshot())

    assert result.document is None
    assert result.surrounding_text is None
    assert result.selection is not None
    assert result.selection.is_collapsed is False
    assert "document" in result.quality.unavailable_fields
    assert "surrounding_text" in result.quality.unavailable_fields
    assert "selection.text" in result.quality.approximate_fields
    assert result.quality.hints == (
        _credited(
            ContextHint(
                id=DOCS_DEGRADED_HINT_ID,
                severity="warning",
                rule_id=DOCS_DEGRADED_RULE_ID,
                app_name="chrome",
            ),
            "google_docs",
        ),
    )


def test_docs_screen_reader_off_status_is_suppressed_with_specific_hint() -> None:
    platform = _snapshot(
        full_text="Document content",
        focus=FocusContext(
            role="edit (50004)",
            name="Document content",
            value_preview="Document content",
            is_editable=True,
            is_password=False,
        ),
    )
    platform = replace(
        platform,
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding_text=SurroundingTextContext(
            before="toolbar text",
            after=(
                "Document content\n￼\nBanner hidden\n￼\n"
                "Screen reader support disabled.\n￼"
            ),
        ),
    )

    result = adjudicate(platform)

    assert result.document is None
    assert result.surrounding_text is None
    assert result.selection == platform.selection
    assert "document" in result.quality.unavailable_fields
    assert "surrounding_text" in result.quality.unavailable_fields
    assert "selection.text" in result.quality.approximate_fields
    assert result.quality.hints == (
        _credited(
            ContextHint(
                id=DOCS_SCREEN_READER_OFF_HINT_ID,
                severity="warning",
                rule_id=DOCS_DEGRADED_RULE_ID,
                app_name="chrome",
            ),
            "google_docs",
        ),
    )


def test_docs_screen_reader_off_phrase_alone_does_not_trigger() -> None:
    platform = _snapshot(
        full_text="A healthy document body",
        focus=FocusContext(role="edit (50004)", name="Document content"),
    )
    platform = replace(
        platform,
        surrounding_text=SurroundingTextContext(
            after="The document says screen reader support disabled."
        ),
    )

    result = adjudicate(platform)

    assert result.document == platform.document
    assert result.surrounding_text == platform.surrounding_text
    assert result.quality.hints == (
        _credited(
            ContextHint(
                id=DOCS_A11Y_OK_HINT_ID,
                severity="info",
                rule_id=DOCS_DEGRADED_RULE_ID,
                app_name="chrome",
            ),
            "google_docs",
        ),
    )


def test_existing_quality_entries_are_preserved_and_deduped() -> None:
    seeded = ContextQuality(
        unavailable_fields=("document", "focus.name"),
        approximate_fields=("selection.text",),
        errors=("provider timed out",),
    )
    result = adjudicate(_snapshot(quality=seeded))

    assert result.quality.unavailable_fields == (
        "document",
        "focus.name",
        "surrounding_text",
    )
    assert result.quality.approximate_fields == ("selection.text",)
    assert result.quality.errors == ("provider timed out",)
    assert len(result.quality.hints) == 1


def test_edge_browser_matches() -> None:
    result = adjudicate(
        _snapshot(app_name="msedge", title="Notes - Google Docs - Microsoft Edge")
    )

    assert result.document is None
    assert result.quality.hints[0].app_name == "msedge"


def test_healthy_docs_text_is_untouched() -> None:
    healthy = "hello world. " * 100
    platform = _snapshot(full_text=healthy)

    result = adjudicate(platform)

    assert result.document == platform.document
    assert result.surrounding_text == platform.surrounding_text
    assert result.selection == platform.selection
    assert result.quality.hints == (
        _credited(
            ContextHint(
                id=DOCS_A11Y_OK_HINT_ID,
                severity="info",
                rule_id=DOCS_DEGRADED_RULE_ID,
                app_name="chrome",
            ),
            "google_docs",
        ),
    )


def test_shell_like_text_in_non_browser_app_is_untouched() -> None:
    platform = _snapshot(app_name="notepad", title="notes - Google Docs - Notepad")

    assert adjudicate(platform) is platform


def test_non_docs_browser_title_is_untouched() -> None:
    platform = _snapshot(title="Inbox - Gmail - Google Chrome")

    assert adjudicate(platform) is platform


def test_non_english_docs_title_falls_through_without_guessing() -> None:
    platform = _snapshot(title="ProdCom - Google Dokumente - Google Chrome")

    assert adjudicate(platform) is platform


def test_missing_document_or_text_is_untouched() -> None:
    no_document = _snapshot(full_text=None)
    no_text = _snapshot(document=DocumentContext(title="ProdCom"), full_text=None)
    empty_text = _snapshot(full_text="")

    assert adjudicate(no_document) is no_document
    assert adjudicate(no_text) is no_text
    assert adjudicate(empty_text) is empty_text


@pytest.mark.parametrize(
    "errors",
    (
        (),
        (
            "selection.text_pattern_unsupported: provider returned no pattern",
            "document.text_pattern_unsupported: provider returned no pattern",
            "focus.value_pattern_unsupported: provider returned no pattern",
            "focus.text_pattern_unsupported: provider returned no pattern",
        ),
    ),
)
def test_docs_without_text_pattern_gets_hint_without_field_changes(
    errors: tuple[str, ...],
) -> None:
    platform = _snapshot(
        full_text=None,
        focus=FocusContext(role="document (50030)"),
        quality=ContextQuality(
            unavailable_fields=("selection", "document", "text"),
            errors=errors,
        ),
    )

    result = adjudicate(platform)

    assert result is not platform
    assert result.quality.hints == (
        _credited(
            ContextHint(
                id=DOCS_A11Y_UNVERIFIED_EMPTY_HINT_ID,
                severity="info",
                rule_id=DOCS_DEGRADED_RULE_ID,
                app_name="chrome",
            ),
            "google_docs",
        ),
    )
    assert result.quality.unavailable_fields == ("selection", "document", "text")
    assert result.quality.errors == errors
    assert result.document is None


def test_docs_without_text_pattern_matches_group_focus_role() -> None:
    platform = _snapshot(full_text=None, focus=FocusContext(role="group (50026)"))

    assert adjudicate(platform).quality.hints != ()


@pytest.mark.parametrize(
    "errors",
    (
        ("capture_timeout",),
        (
            "selection.text_pattern_unsupported: provider returned no pattern",
            "capture_timeout",
        ),
    ),
)
def test_docs_without_text_pattern_skips_on_capture_errors(
    errors: tuple[str, ...],
) -> None:
    platform = _snapshot(
        full_text=None,
        focus=FocusContext(role="document (50030)"),
        quality=ContextQuality(errors=errors),
    )

    assert adjudicate(platform) is platform


def test_docs_without_text_pattern_skips_non_editor_focus() -> None:
    button_focus = _snapshot(full_text=None, focus=FocusContext(role="button (50000)"))
    no_focus = _snapshot(full_text=None)

    assert adjudicate(button_focus) is button_focus
    assert adjudicate(no_focus) is no_focus


def test_no_active_window_is_untouched() -> None:
    platform = _snapshot(active=False)

    assert adjudicate(platform) is platform


def test_long_document_starting_with_shell_prefix_is_untouched() -> None:
    long_text = "Document content ￼ " + "real words " * 40
    platform = _snapshot(full_text=long_text)

    assert len(long_text) >= 200
    result = adjudicate(platform)

    assert result.document == platform.document
    assert result.quality.hints[0].id == DOCS_A11Y_OK_HINT_ID


def test_shipped_entries_compile_the_docs_then_the_grid_cell_rule() -> None:
    assert [rule.rule_id for rule in _BUILTIN.rules] == [
        DOCS_DEGRADED_RULE_ID,
        GRID_CELL_ENTRY_RULE_ID,
    ]
    assert adjudicate(_snapshot()).document is None


def test_a_capture_without_text_says_nothing_about_docs() -> None:
    # A slow-window sample asks for windows and focus only: an empty result
    # there must not read as an empty document.
    platform = _snapshot(
        full_text=None, focus=FocusContext(role="document (50030)"), text_attempted=False
    )

    assert adjudicate(platform) is platform


@pytest.mark.parametrize("password", [True, False, None])
def test_sheets_gridcell_promotes_editability_and_preserves_raw_focus(
    password: bool | None,
) -> None:
    platform = _sheets_snapshot(password=password)
    raw_focus = platform.focus
    assert raw_focus is not None

    result = adjudicate(platform)

    assert platform.focus is raw_focus
    assert platform.focus.is_editable is False
    assert platform.focus.text_entry_mode is None
    assert result.focus is not None
    assert result.focus.is_editable is True
    assert result.focus.text_entry_mode == "replace_entire_target"
    assert result.focus.role == raw_focus.role
    assert result.focus.element_ref == raw_focus.element_ref
    assert result.focus.name == raw_focus.name
    assert result.focus.value_preview == raw_focus.value_preview
    assert result.focus.owner_window == raw_focus.owner_window
    assert result.focus.is_password is password
    assert result.quality.hints == (
        _credited(
            ContextHint(
                id=GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
                severity="info",
                rule_id=GRID_CELL_ENTRY_RULE_ID,
                app_name="chrome",
            ),
            "google_sheets",
        ),
        _credited(
            ContextHint(
                id=GRIDCELL_FRESH_ENTRY_HINT_ID,
                severity="info",
                rule_id=GRID_CELL_ENTRY_RULE_ID,
                app_name="chrome",
            ),
            "google_sheets",
        ),
    )


@pytest.mark.parametrize(
    "platform",
    [
        _sheets_snapshot(editable=True),
        _sheets_snapshot(editable=None),
        _sheets_snapshot(title="Budget- Google Sheets - Google Chrome"),
        _sheets_snapshot(title="Inbox - Gmail - Google Chrome"),
        _sheets_snapshot(role="button (50000)"),
        _sheets_snapshot(app_name="notepad"),
        _sheets_snapshot(backend="dryrun"),
        _sheets_snapshot(owner_matches=False),
        _sheets_snapshot(foreground_consistent=False),
    ],
)
def test_sheets_rule_rejects_nonmatching_snapshots(
    platform: PlatformContextSnapshot,
) -> None:
    assert adjudicate(platform) is platform


def test_override_verdict_with_no_focus_only_merges_hint() -> None:
    hint = ContextHint(
        id=GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
        severity="info",
        rule_id=GRID_CELL_ENTRY_RULE_ID,
        app_name="chrome",
    )
    rule = AppContextRule(
        "synthetic_override",
        lambda _window, _platform: ContextAdjudication(
            focus_editable_override=True,
            focus_text_entry_mode_override="replace_entire_target",
            hints=(hint,),
        ),
    )
    platform = _snapshot(focus=None)

    result = adjudicate_snapshot(platform, (rule,))

    assert result.focus is None
    assert result.quality.hints == (hint,)
    assert replace(result, quality=platform.quality) == platform


def test_empty_rule_registry_disables_default_adjudication() -> None:
    platform = _sheets_snapshot()

    assert adjudicate_snapshot(platform, ()) is platform
