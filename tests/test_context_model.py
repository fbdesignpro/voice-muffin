# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from voice_muffin.context.model import (
    CapabilityReport,
    ContextConsistency,
    ContextHint,
    ContextQuality,
    ContextSnapshot,
    DocumentContext,
    DocumentRef,
    ElementRef,
    FocusContext,
    PlatformContext,
    Rect,
    SelectionContext,
    SurroundingTextContext,
    SyntaxContext,
    TextRangeRef,
    VoiceMuffinContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)


def test_context_dtos_are_frozen() -> None:
    ref = WindowRef("test", "window-1")
    values = (
        ref,
        DocumentRef("test", "document-1"),
        ElementRef("test", "element-1"),
        TextRangeRef("test", "range-1"),
        Rect(),
        PlatformContext(),
        WindowInfo(ref),
        WindowCatalog(),
        FocusContext(),
        SelectionContext(),
        DocumentContext(),
        SurroundingTextContext(),
        SyntaxContext(),
        VoiceMuffinContext(),
        CapabilityReport(),
        ContextHint("hint-1"),
        ContextQuality(),
        ContextConsistency(),
        ContextSnapshot(),
    )

    for value in values:
        field_name = next(iter(value.__dataclass_fields__))
        with pytest.raises(FrozenInstanceError):
            setattr(value, field_name, None)


def test_context_defaults_are_stable_and_future_fields_are_optional() -> None:
    snapshot = ContextSnapshot()

    assert snapshot.schema_version == 1
    assert snapshot.windows == WindowCatalog()
    assert snapshot.focus is None
    assert snapshot.selection is None
    assert snapshot.document is None
    assert snapshot.surrounding_text is None
    assert snapshot.syntax is None
    assert snapshot.voice_muffin == VoiceMuffinContext()
    assert snapshot.quality == ContextQuality()
    assert snapshot.consistency == ContextConsistency()


def test_window_catalog_active_info_requires_a_resolved_reference() -> None:
    first_ref = WindowRef("test", "one")
    second_ref = WindowRef("test", "two")
    first = WindowInfo(first_ref, title="One")

    assert WindowCatalog().active_info() is None
    assert WindowCatalog(active_window=second_ref, windows=(first,)).active_info() is None
    assert WindowCatalog(active_window=first_ref, windows=(first,)).active_info() is first


def test_capabilities_and_per_capture_quality_are_distinct() -> None:
    capabilities = CapabilityReport(can_list_windows=True)
    quality = ContextQuality(
        unavailable_fields=("selection.text",),
        approximate_fields=("document.full_text",),
        permission_denied_fields=("focus.value_preview",),
        errors=("provider timed out",),
    )
    snapshot = ContextSnapshot(capabilities=capabilities, quality=quality)

    assert snapshot.capabilities.can_list_windows
    assert snapshot.quality.unavailable_fields == ("selection.text",)
    assert not hasattr(snapshot.capabilities, "unavailable_fields")


def test_context_hints_ride_quality_with_stable_defaults() -> None:
    hint = ContextHint(
        id="docs_braille_off_or_empty",
        rule_id="google_docs_degraded_a11y",
        app_name="chrome",
    )
    quality = ContextQuality(hints=(hint,))

    assert quality.hints == (hint,)
    assert hint.severity == "warning"
    assert ContextQuality().hints == ()


def test_focus_text_entry_mode_accepts_only_reviewed_whole_target_mode() -> None:
    assert (
        FocusContext(text_entry_mode="replace_entire_target").text_entry_mode
        == "replace_entire_target"
    )
    with pytest.raises(ValueError, match="unsupported focus text-entry mode"):
        FocusContext(text_entry_mode="unsupported")  # type: ignore[arg-type]
