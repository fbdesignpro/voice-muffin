# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from voice_muffin.commands.model import ResolvedWindowTarget
from voice_muffin.commands.slots import WindowSlotResolver
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.recognition.spoken_forms import SpokenForm
from voice_muffin.recognition.window_vocabulary import window_vocabulary_input


@pytest.mark.parametrize(
    ("title", "spoken", "expected_tokens"),
    [
        ("7-target.txt", ("seven",), ("seven",)),
        ("m7-target.txt", ("m", "seven"), ("m", "seven")),
        ("v17", ("v", "seventeen"), ("v", "seventeen")),
        ("v17", ("v", "one", "seven"), ("v", "one", "seven")),
        ("build42", ("build", "forty", "two"), ("build", "forty", "two")),
        ("build42", ("build", "four", "two"), ("build", "four", "two")),
    ],
)
def test_numeric_and_alphanumeric_transcripts_resolve_fresh_windows(
    title: str,
    spoken: tuple[str, ...],
    expected_tokens: tuple[str, ...],
) -> None:
    window = _window("target", app="Editor", title=title)

    result = WindowSlotResolver().resolve(spoken, _snapshot(window))

    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == window.ref
    assert result.spoken_tokens == expected_tokens
    assert result.spoken_form_provenance


@pytest.mark.parametrize("spoken", [("m7",), ("7",), ("v17",)])
def test_retained_orthographic_literals_still_resolve(spoken: tuple[str, ...]) -> None:
    window = _window("target", app="Editor", title="m7 7 v17")

    result = WindowSlotResolver().resolve(spoken, _snapshot(window))

    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == window.ref


def test_generated_app_terms_retain_weight_three_over_title_weight_one() -> None:
    app_match = _window("app", app="v17", title="Other", z_order=10)
    title_match = _window("title", app="Other", title="v17", z_order=0)

    result = WindowSlotResolver().resolve(
        ("v", "seventeen"),
        _snapshot(title_match, app_match),
    )

    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == app_match.ref
    assert result.score == 6


def test_generated_form_collision_uses_lru_z_order_tie_breaking() -> None:
    numeric = _window("numeric", app="Editor", title="7", z_order=0)
    literal = _window("literal", app="Editor", title="seven", z_order=10)
    resolver = WindowSlotResolver()

    active_result = resolver.resolve(
        ("seven",),
        _snapshot(numeric, literal, active_ref=literal.ref),
    )
    z_order_result = resolver.resolve(("seven",), _snapshot(literal, numeric))

    assert isinstance(active_result, ResolvedWindowTarget)
    assert active_result.ref == literal.ref
    assert active_result.tie_break_class == "z_order"
    assert isinstance(z_order_result, ResolvedWindowTarget)
    assert z_order_result.ref == literal.ref
    assert z_order_result.tie_break_class == "z_order"

    stable_numeric = _window("a-numeric", app="Editor", title="7", z_order=0)
    stable_literal = _window("z-literal", app="Editor", title="seven", z_order=0)
    stable_result = resolver.resolve(
        ("seven",),
        _snapshot(stable_literal, stable_numeric),
    )
    assert isinstance(stable_result, ResolvedWindowTarget)
    assert stable_result.ref == stable_numeric.ref
    assert stable_result.tie_break_class == "stable_ref"


def test_punctuation_delimited_identifier_accepts_distinctive_component_subset() -> None:
    target = _window("target", app="Editor", title="m7-target.txt")
    other = _window("other", app="Editor", title="Notes")

    result = WindowSlotResolver().resolve(("seven", "target"), _snapshot(other, target))

    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == target.ref
    assert result.score == 2


def test_one_injected_provider_drives_bias_and_fresh_resolution() -> None:
    provider = FixtureSpokenFormProvider()
    target = _window("target", app="Editor", title="widget7")
    source = window_vocabulary_input(
        WindowCatalog(windows=(target,)),
        captured_at_ns=1,
        provider=provider,
    )

    result = WindowSlotResolver(provider).resolve(("fixture",), _snapshot(target))

    assert source.provider_locale == "fixture"
    assert "fixture" in source.source_candidate_words
    assert "widget7" in source.source_candidate_words
    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == target.ref
    assert result.spoken_form_provenance == ("alphanumeric_split",)


class FixtureSpokenFormProvider:
    locale = "fixture"

    def forms_for_token(self, token: str) -> tuple[SpokenForm, ...]:
        if token == "widget7":
            return (SpokenForm(("fixture",), "alphanumeric_split"),)
        return (SpokenForm((token,), "literal"),)


def _snapshot(
    *windows: WindowInfo,
    active_ref: WindowRef | None = None,
) -> ContextSnapshot:
    return ContextSnapshot(
        windows=WindowCatalog(active_window=active_ref, windows=windows),
        capabilities=CapabilityReport(can_list_windows=True),
    )


def _window(
    opaque_id: str,
    *,
    app: str,
    title: str,
    z_order: int | None = 0,
) -> WindowInfo:
    return WindowInfo(
        WindowRef("fake", opaque_id),
        app_name=app,
        title=title,
        is_visible=True,
        z_order=z_order,
    )
