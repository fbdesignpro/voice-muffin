# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M136: application entries decide where the context detectors run."""

from __future__ import annotations

from dataclasses import replace

from tests.m136_helpers import SHIPPED_APPLICATIONS
from tests.test_context_status_sampler import OWN_PID, Harness
from voice_muffin.applications.effective import ApplicationCatalog, EffectiveApplication
from voice_muffin.applications.model import (
    ApplicationBehaviors,
    ApplicationDefinition,
    ApplicationMatch,
    TypingMode,
)
from voice_muffin.context.app_rules import (
    DOCS_A11Y_OK_HINT_ID,
    DOCS_DEGRADED_HINT_ID,
    DOCS_DEGRADED_RULE_ID,
    GRID_CELL_ENTRY_RULE_ID,
    GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
    adjudicate_snapshot,
)
from voice_muffin.context.model import (
    ContextHint,
    DocumentContext,
    ElementRef,
    FocusContext,
    PlatformContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import ContextStatusConfig
from voice_muffin.platform.base import CaptureGroup, PlatformContextSnapshot

_SHELL_TEXT = "Document content\n￼\n￼\nBanner hidden \n￼\nBraille support enabled\n￼"
_ACTIVE = WindowRef("dryrun", "docs")


def _entry(
    entry_id: str,
    *,
    programs: tuple[str, ...] = (),
    titles: tuple[str, ...] = (),
    typing: TypingMode = "default",
    cell_entry: bool = False,
    docs: bool = False,
    note: str = "",
    builtin: bool = False,
) -> EffectiveApplication:
    return EffectiveApplication(
        ApplicationDefinition(
            entry_id,
            entry_id.replace("_", " ").title(),
            ApplicationMatch(programs, titles),
            ApplicationBehaviors(typing, cell_entry, docs),
            note,
        ),
        builtin,
    )


def _window(title: str, app_name: str = "chrome") -> WindowInfo:
    return WindowInfo(_ACTIVE, title=title, app_name=app_name, process_id=OWN_PID + 1)


def _docs_platform(*, full_text: str = _SHELL_TEXT, backend: str = "dryrun") -> (
    PlatformContextSnapshot
):
    return PlatformContextSnapshot(
        platform=PlatformContext(backend=backend),
        windows=WindowCatalog(
            active_window=_ACTIVE,
            windows=(_window("Plan - Google Docs - Google Chrome"),),
        ),
        focus=FocusContext(role="document (50030)", is_editable=True, owner_window=_ACTIVE),
        document=DocumentContext(full_text=full_text, full_text_available=True),
        surrounding_text=SurroundingTextContext(before="Banner hidden "),
        obtained_groups=frozenset(CaptureGroup),
        foreground_consistent=True,
    )


def _sheets_platform(title: str = "Budget - Google Sheets - Google Chrome") -> (
    PlatformContextSnapshot
):
    return PlatformContextSnapshot(
        platform=PlatformContext(backend="windows"),
        windows=WindowCatalog(active_window=_ACTIVE, windows=(_window(title),)),
        focus=FocusContext(
            element_ref=ElementRef("windows", "cell"),
            role="data_item (50029)",
            is_editable=False,
            owner_window=_ACTIVE,
        ),
        obtained_groups=frozenset(CaptureGroup),
        foreground_consistent=True,
    )


def test_matching_puts_the_most_specific_entry_first_then_the_users() -> None:
    catalog = ApplicationCatalog((
        _entry("chrome_any", programs=("chrome",)),
        _entry("docs_title", titles=(" - Google Docs",)),
        _entry("google_docs", programs=("chrome",), titles=(" - Google Docs",), builtin=True),
        _entry("my_docs", programs=("chrome",), titles=(" - Google Docs",)),
        _entry("notepad", programs=("notepad",)),
    ))

    order = [entry.id for entry in catalog.matching(_window("Plan - Google Docs"))]

    assert order == ["my_docs", "google_docs", "docs_title", "chrome_any"]


def test_typing_comes_from_the_first_matching_entry_that_has_a_preference() -> None:
    catalog = ApplicationCatalog((
        _entry("chrome_exact", programs=("chrome",), typing="exact"),
        _entry("google_docs", programs=("chrome",), titles=(" - Google Docs",), builtin=True),
    ))

    typing = catalog.typing_for(_window("Plan - Google Docs"))
    assert typing is not None
    assert (typing.application_id, typing.typing) == ("chrome_exact", "exact")
    smart = ApplicationCatalog((
        *catalog.entries,
        _entry("docs_smart", programs=("chrome",), titles=(" - Google Docs",), typing="smart"),
    ))
    assert smart.typing_for(_window("Plan - Google Docs")).typing == "smart"  # type: ignore[union-attr]
    assert catalog.typing_for(_window("Notes", "notepad")) is None


def test_typing_digest_follows_typing_and_never_a_note() -> None:
    base = ApplicationCatalog((_entry("notepad", programs=("notepad",), typing="exact"),))
    noted = ApplicationCatalog((
        _entry("notepad", programs=("notepad",), typing="exact", note="Changed."),
    ))
    smart = ApplicationCatalog((_entry("notepad", programs=("notepad",), typing="smart"),))

    assert base.typing_digest == noted.typing_digest != smart.typing_digest


def test_a_behavior_nobody_turns_on_compiles_no_rule() -> None:
    catalog = ApplicationCatalog((_entry("notepad", programs=("notepad",), typing="exact"),))

    assert catalog.rules == ()
    assert [rule.rule_id for rule in SHIPPED_APPLICATIONS.rules] == [
        DOCS_DEGRADED_RULE_ID,
        GRID_CELL_ENTRY_RULE_ID,
    ]


def test_on_off_behaviors_add_up_so_a_note_entry_never_turns_one_off() -> None:
    # A more specific entry of the user's that only holds a note.
    budget = _entry(
        "budget", programs=("chrome",), titles=("Budget",), note="Shared with the team."
    )
    catalog = ApplicationCatalog((*SHIPPED_APPLICATIONS.entries, budget))

    result = adjudicate_snapshot(_sheets_platform(), catalog.rules)

    assert result.focus is not None and result.focus.is_editable is True
    hint = result.quality.hints[0]
    # Credited to the entry that turned the behavior on, not to the note.
    assert (hint.id, hint.application_id) == (GRIDCELL_KEYBOARD_EDITABLE_HINT_ID, "google_sheets")


def test_the_grid_cell_behavior_runs_for_any_application_that_turns_it_on() -> None:
    excel = _entry("excel_web", titles=(" - Excel",), cell_entry=True)
    catalog = ApplicationCatalog((excel,))

    result = adjudicate_snapshot(_sheets_platform("Plan.xlsx - Excel - Chrome"), catalog.rules)
    assert result.focus is not None and result.focus.text_entry_mode == "replace_entire_target"
    assert {hint.application_id for hint in result.quality.hints} == {"excel_web"}
    # Without the entry the same cell stays read-only.
    platform = _sheets_platform("Plan.xlsx - Excel - Chrome")
    assert adjudicate_snapshot(platform, SHIPPED_APPLICATIONS.rules) is platform


def test_a_warning_carries_its_applications_note_and_an_info_hint_does_not() -> None:
    catalog = ApplicationCatalog((
        _entry(
            "google_docs", programs=("chrome",), titles=(" - Google Docs",), docs=True,
            note="Turn braille on.", builtin=True,
        ),
    ))

    degraded = adjudicate_snapshot(_docs_platform(), catalog.rules)
    (warning,) = degraded.quality.hints
    assert (warning.id, warning.severity) == (DOCS_DEGRADED_HINT_ID, "warning")
    assert (warning.application_id, warning.application_label, warning.application_note) == (
        "google_docs", "Google Docs", "Turn braille on.",
    )
    healthy = adjudicate_snapshot(_docs_platform(full_text="Real words. " * 30), catalog.rules)
    (info,) = healthy.quality.hints
    assert (info.id, info.application_id, info.application_note) == (
        DOCS_A11Y_OK_HINT_ID, "google_docs", "",
    )


def test_editing_the_docs_match_narrows_the_check_but_never_widens_it() -> None:
    # An entry that turns the check on for every Chrome window still needs a Docs title.
    everywhere = ApplicationCatalog((
        _entry("google_docs", programs=("chrome",), docs=True, builtin=True),
    ))
    gmail = replace(
        _docs_platform(),
        windows=WindowCatalog(active_window=_ACTIVE, windows=(_window("Inbox - Gmail"),)),
    )
    assert adjudicate_snapshot(gmail, everywhere.rules) is gmail
    # Narrowed to Edge only, a Chrome Docs tab is no longer checked.
    edge_only = ApplicationCatalog((
        _entry("google_docs", programs=("msedge",), titles=(" - Google Docs",), docs=True),
    ))
    platform = _docs_platform()
    assert adjudicate_snapshot(platform, edge_only.rules) is platform


def _docs_harness(config: ContextStatusConfig | None = None) -> Harness:
    harness = Harness(config=config)
    harness.backend.platform_context = _docs_platform()
    harness.backend.current_foreground_stamp = _ACTIVE
    return harness


def test_an_idle_sample_reports_the_docs_warning_with_its_note() -> None:
    harness = _docs_harness()

    sample = harness.settle_and_sample()

    docs = SHIPPED_APPLICATIONS.entry("google_docs")
    assert docs is not None
    assert [(hint.id, hint.application_id, hint.application_note) for hint in sample.hints] == [
        (DOCS_DEGRADED_HINT_ID, "google_docs", docs.definition.note),
    ]


def test_a_slow_window_sample_says_nothing_about_docs() -> None:
    config = ContextStatusConfig(sampling=True, slow_window_ms=300, backoff_reset_s=120)
    harness = _docs_harness(config)
    harness.backend.duration_ms = 450.0
    assert harness.settle_and_sample().hints
    harness.backend.duration_ms = 20.0

    reduced = harness.settle_and_sample()

    assert reduced.sampler is not None and reduced.sampler.backoff == "slow_window"
    assert reduced.hints == ()


def test_an_idle_sample_sees_a_sheets_cell_as_editable() -> None:
    harness = Harness()
    harness.backend.platform_context = replace(
        _sheets_platform(),
        platform=PlatformContext(backend="windows"),
    )
    harness.backend.current_foreground_stamp = _ACTIVE

    sample = harness.settle_and_sample()

    assert [hint.application_id for hint in sample.hints] == ["google_sheets", "google_sheets"]
    # Without the rule the same capture reads as a known read-only target.
    assert (sample.status.target, sample.status.target_reason) == ("ok", "reliable")


def test_a_failing_rule_never_stops_sampling() -> None:
    def broken() -> tuple[()]:
        raise RuntimeError("rule exploded")

    harness = _docs_harness()
    harness.sampler._app_rules = broken  # type: ignore[assignment]

    sample = harness.settle_and_sample()

    assert sample.hints == ()
    assert any("rule exploded" in error for error in harness.sampler.diagnostics().errors)


def test_hints_compare_by_value_including_the_application() -> None:
    plain = ContextHint("x", "warning", "rule", "chrome")
    assert plain != replace(plain, application_id="google_docs")
