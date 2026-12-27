# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from voice_muffin.commands.model import ResolvedWindowTarget
from voice_muffin.commands.slots import (
    SlotResolutionFailure,
    WindowSlotResolver,
    tokenize_context_target,
)
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)


def test_context_target_tokenizer_splits_unicode_punctuation_and_whitespace() -> None:
    expected = ("foo", "bar")

    assert tokenize_context_target("foo bar") == expected
    assert tokenize_context_target("FOO-bar") == expected
    assert tokenize_context_target("foo.bar") == expected
    assert tokenize_context_target("foo/bar") == expected
    assert tokenize_context_target("foo—bar") == expected
    assert tokenize_context_target(("foo/bar",)) == expected


def test_app_name_score_beats_title_only_match() -> None:
    app_match = _window("app", app="Google Chrome", title="Docs")
    title_match = _window("title", app="Browser", title="Chrome Docs")

    result = WindowSlotResolver().resolve(
        ("chrome",),
        _snapshot(app_match, title_match),
    )

    assert result == ResolvedWindowTarget(
        app_match.ref,
        "Docs",
        "Google Chrome",
        3,
        ("chrome",),
    )


def test_multi_token_target_requires_every_token_and_uses_prefix_matching() -> None:
    supported = _window("supported", app="Google Chrome", title="Voice Muffin")
    missing_token = _window("missing", app="Google Chrome", title="Other")

    result = WindowSlotResolver().resolve(
        ("chr", "voice"),
        _snapshot(supported, missing_token),
    )

    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == supported.ref
    assert result.score == 4
    assert result.spoken_tokens == ("chr", "voice")


def test_equal_best_candidates_prefer_backmost_z_order_as_an_lru_proxy() -> None:
    first = _window("z-last", app="Editor", title="Project", z_order=10)
    second = _window("z-first", app="Editor", title="Project", z_order=0)
    resolver = WindowSlotResolver()

    forward = resolver.resolve(("editor",), _snapshot(first, second))
    reverse = resolver.resolve(("editor",), _snapshot(second, first))

    assert isinstance(forward, ResolvedWindowTarget)
    assert isinstance(reverse, ResolvedWindowTarget)
    assert forward.ref == first.ref
    assert reverse.ref == first.ref


def test_known_z_order_precedes_missing_z_order() -> None:
    missing = _window("a-missing", app="Editor", title="One", z_order=None)
    captured = _window("z-captured", app="Editor", title="Two", z_order=50)

    result = WindowSlotResolver().resolve(
        ("editor",),
        _snapshot(missing, captured),
    )

    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == captured.ref


def test_equal_targets_skip_the_active_window_to_allow_toggling() -> None:
    first = _window("first", app="Editor", title="One", z_order=1)
    active = _window("active", app="Editor", title="Two", z_order=0)

    result = WindowSlotResolver().resolve(
        ("editor",),
        _snapshot(first, active, active_ref=active.ref),
    )

    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == first.ref


def test_stale_per_entry_active_flag_does_not_override_lru_z_order() -> None:
    stale = _window("stale", app="Editor", title="One", z_order=10, is_active=True)
    other = _window("other", app="Editor", title="Two", z_order=5)

    result = WindowSlotResolver().resolve(
        ("editor",),
        _snapshot(stale, other),
    )

    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == stale.ref


def test_missing_or_equal_z_order_uses_stable_reference_fallback() -> None:
    later = _window("z-reference", app="Editor", title="One", z_order=None)
    earlier = _window("a-reference", app="Editor", title="Two", z_order=None)
    resolver = WindowSlotResolver()

    forward = resolver.resolve(("editor",), _snapshot(later, earlier))
    reverse = resolver.resolve(("editor",), _snapshot(earlier, later))

    assert isinstance(forward, ResolvedWindowTarget)
    assert isinstance(reverse, ResolvedWindowTarget)
    assert forward.ref == earlier.ref
    assert reverse.ref == earlier.ref


def test_minimized_window_is_eligible() -> None:
    minimized = _window(
        "minimized",
        app="Notepad",
        title="Notes",
        minimized=True,
    )

    result = WindowSlotResolver().resolve(("notepad",), _snapshot(minimized))

    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == minimized.ref


def test_punctuation_only_and_zero_matches_reject_with_target_diagnostics() -> None:
    snapshot = _snapshot(_window("notes", app="Notepad", title="Notes"))
    resolver = WindowSlotResolver()

    punctuation = resolver.resolve(("—",), snapshot)
    missing = resolver.resolve(("chrome",), snapshot)

    assert isinstance(punctuation, SlotResolutionFailure)
    assert punctuation.reason == "window_not_found"
    assert "target tokens: ()" in punctuation.details
    assert isinstance(missing, SlotResolutionFailure)
    assert missing.reason == "window_not_found"
    assert "chrome" in missing.details


def test_missing_catalog_capability_or_entries_is_context_unavailable() -> None:
    window = _window("notes", app="Notepad", title="Notes")
    resolver = WindowSlotResolver()

    incapable = resolver.resolve(
        ("notepad",),
        ContextSnapshot(
            windows=WindowCatalog(windows=(window,)),
            capabilities=CapabilityReport(can_list_windows=False),
        ),
    )
    empty = resolver.resolve(
        ("notepad",),
        ContextSnapshot(capabilities=CapabilityReport(can_list_windows=True)),
    )

    assert incapable == SlotResolutionFailure(
        "context_unavailable",
        "window catalog is unavailable",
    )
    assert empty == incapable


def test_many_equal_candidates_resolve_backmost() -> None:
    windows = tuple(
        _window(
            f"{index}-{'r' * 200}",
            app="Editor " + "a" * 200,
            title="Project " + "t" * 200,
            z_order=index,
        )
        for index in range(20)
    )

    result = WindowSlotResolver().resolve(("editor",), _snapshot(*windows))

    assert isinstance(result, ResolvedWindowTarget)
    assert result.ref == windows[-1].ref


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
    minimized: bool = False,
    z_order: int | None = 0,
    is_active: bool = False,
) -> WindowInfo:
    return WindowInfo(
        ref=WindowRef("test", opaque_id),
        app_name=app,
        title=title,
        is_visible=True,
        is_active=is_active,
        is_minimized=minimized,
        z_order=z_order,
    )
