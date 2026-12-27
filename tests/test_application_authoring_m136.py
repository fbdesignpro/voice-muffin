# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M136: authoring the user's application entries and switch names."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.m133_helpers import config_at
from voice_muffin.applications.model import (
    ApplicationBehaviors,
    ApplicationDefinition,
    ApplicationMatch,
)
from voice_muffin.applications.store import ApplicationStore
from voice_muffin.authoring.applications import ApplicationAuthoringService
from voice_muffin.commands.application_preferences import ApplicationPreference
from voice_muffin.context.model import WindowInfo, WindowRef
from voice_muffin.core.json_store import AuthoringConflictError
from voice_muffin.gui.authoring_host import AuthoringHost
from voice_muffin.platform.open_windows import list_open_windows, pickable_windows
from voice_muffin.recognition.vosk import missing_model_words
from voice_muffin.runtime.bootstrap import EnvironmentOptions

FAT = ApplicationPreference("fat g", r"C:\Apps\fat.exe", "Fat G Main", "fat")
NOTEPAD = ApplicationDefinition(
    "app_notepad", "Notepad", ApplicationMatch(programs=("notepad",)),
    ApplicationBehaviors(typing="exact"),
)


def _service(
    tmp_path: Path, *, known: set[str] | None = None, max_words: int | None = None
) -> ApplicationAuthoringService:
    extra = "" if max_words is None else (
        f"[recognition]\nbias_context_max_dynamic_words = {max_words}\n"
    )
    config = config_at(tmp_path, extra=extra)
    return ApplicationAuthoringService(
        config,
        ApplicationStore.from_app_config(config),
        word_checker=(
            (lambda _words: None)
            if known is None
            else (lambda words: tuple(word for word in words if word not in known))
        ),
    )


def test_a_switch_name_is_renamed_in_place_and_deleted(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.save_switch_name(FAT, base=None)

    service.save_switch_name(replace(FAT, phrase="fatty"), base=FAT)

    names = service.snapshot().switch_names
    assert [entry.phrase for entry in names.entries] == ["fatty"]
    service.delete_switch_name("fatty", base=replace(FAT, phrase="fatty"))
    assert service.snapshot().switch_names.entries == ()


def test_a_name_that_another_program_has_is_refused(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.save_switch_name(FAT, base=None)
    other = ApplicationPreference("fat g", r"C:\Other\other.exe", "Other", "other")

    with pytest.raises(ValueError, match="already opens fat"):
        service.save_switch_name(other, base=None)


def test_unknown_words_are_refused_and_unchecked_ones_noted(tmp_path: Path) -> None:
    checked = _service(tmp_path / "checked", known={"fat"})
    with pytest.raises(ValueError, match="Not in the recognizer's vocabulary: g"):
        checked.save_switch_name(FAT, base=None)
    assert checked.check_words("Fat G").unknown == ("g",)

    unchecked = _service(tmp_path / "unchecked")
    result = unchecked.save_switch_name(FAT, base=None)
    assert not result.checked
    assert result.message == "Words are checked once Voice Muffin is loaded."


def test_the_word_budget_counts_every_name_but_the_one_being_renamed(tmp_path: Path) -> None:
    service = _service(tmp_path, max_words=2)
    service.save_switch_name(FAT, base=None)
    # Renaming may reuse the words the old name frees.
    service.save_switch_name(replace(FAT, phrase="big fat"), base=FAT)
    with pytest.raises(ValueError, match="at most 2 different words"):
        service.save_switch_name(
            ApplicationPreference("code", r"C:\Code\code.exe", "Code", "code"), base=None
        )


def test_an_edit_based_on_an_old_record_is_refused(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.save_switch_name(FAT, base=None)
    # Voice teaching replaced the destination meanwhile.
    service.store.save_switch_name(replace(FAT, title="Taught again"))

    with pytest.raises(AuthoringConflictError, match="changed elsewhere"):
        service.save_switch_name(replace(FAT, phrase="fatty"), base=FAT)
    service.save_application(NOTEPAD, base=None)
    with pytest.raises(AuthoringConflictError):
        service.save_application(replace(NOTEPAD, note="Mine."), base=None)


def test_a_built_in_entry_is_changed_as_the_user_has_it(tmp_path: Path) -> None:
    service = _service(tmp_path)
    docs = service.current_builtin("google_docs")
    assert docs is not None
    changed = replace(docs, note="Mine.", behaviors=replace(docs.behaviors,
                                                             docs_accessibility=False))

    service.save_application(changed, base=docs)

    now = service.current_builtin("google_docs")
    assert now is not None and now.note == "Mine." and now.behaviors.docs_accessibility
    with pytest.raises(AuthoringConflictError):
        service.save_application(replace(changed, note="Again."), base=docs)
    service.restore_builtin("google_docs")
    assert service.current_builtin("google_docs") == docs


def test_new_ids_never_take_a_built_in_or_an_existing_one(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.save_application(NOTEPAD, base=None)

    assert service.new_application_id("Notepad") == "app_notepad_2"
    assert service.new_application_id("Google Docs") == "app_google_docs"


def _window(title: str, executable: str | None, *, pid: int = 1, visible: bool = True) -> Any:
    return WindowInfo(
        WindowRef("test", title), title, "app", app_id=executable, process_id=pid,
        is_visible=visible,
    )


def test_only_visible_titled_windows_of_other_programs_are_offered() -> None:
    windows = (
        _window("Notes", r"C:\Apps\notes.exe"),
        _window("Notes", r"C:\Apps\notes.exe"),
        _window("", r"C:\Apps\blank.exe"),
        _window("Hidden", r"C:\Apps\hidden.exe", visible=False),
        _window("No program", None),
        _window("Voice Muffin", r"C:\VM\python.exe", pid=7),
    )

    offered = pickable_windows(windows, exclude_process_id=7)

    assert [value.title for value in offered] == ["Notes"]
    failed = list_open_windows(capture=lambda: (_ for _ in ()).throw(OSError("denied")))
    assert failed.windows == () and "denied" in failed.unavailable


def test_windows_are_offered_by_program_then_program_file_then_title() -> None:
    def window(title: str, app_name: str, executable: str) -> WindowInfo:
        return WindowInfo(
            WindowRef("test", title), title, app_name, app_id=executable, is_visible=True,
        )

    offered = pickable_windows((
        window("Zebra notes", "notes", r"C:\Apps\notes.exe"),
        window("Inbox", "outlook", r"C:\Office\outlook.exe"),
        window("Apple notes", "notes", r"D:\Other\notes.exe"),
        window("Archive", "notes", r"C:\Apps\notes.exe"),
        window("Build", "Code", r"C:\VS\code.exe"),
    ), exclude_process_id=None)

    assert [(value.app_name, value.title) for value in offered] == [
        ("Code", "Build"), ("notes", "Archive"), ("notes", "Zebra notes"),
        ("notes", "Apple notes"), ("outlook", "Inbox"),
    ]


def test_the_model_is_asked_for_each_word_once() -> None:
    asked: list[str] = []

    class Model:
        def vosk_model_find_word(self, word: str) -> int:
            asked.append(word)
            return -1 if word == "zzz" else 3

    assert missing_model_words(Model(), ("fat", "zzz", "fat")) == ("zzz",)
    assert asked == ["fat", "zzz"]
    assert missing_model_words(object(), ("fat",)) is None


def test_the_host_borrows_the_runtimes_store_and_owns_one_only_without_it(
    tmp_path: Path,
) -> None:
    config = config_at(tmp_path)
    runtime_store = ApplicationStore.from_app_config(config)
    environment: list[Any] = [None]
    published: list[str] = []
    host = AuthoringHost(
        EnvironmentOptions(), lambda: environment[0],
        applications_published=lambda: published.append("applications"),
        config_loader=lambda _options: config,
    )

    with host.service() as service:
        own = service.applications_service().store
    assert own is not runtime_store
    own.save_switch_name(FAT)
    assert published == ["applications"]

    lexicon = SimpleNamespace(closed=False, add_publication_listener=lambda _l: lambda: None)
    environment[0] = SimpleNamespace(
        config=config, lexicon_store=lexicon, application_store=runtime_store, model=None,
    )
    with host.service() as service:
        assert service.applications_service().store is runtime_store
    # The store the host opened itself was closed before the runtime's took over.
    assert own.closed and not runtime_store.closed
    host.close()
    assert not runtime_store.closed


def test_a_burst_of_application_changes_posts_one_notice_until_read() -> None:
    import queue

    from voice_muffin.gui.presenter import ApplicationsPublishedMsg
    from voice_muffin.gui.workers import GuiWorkers
    from voice_muffin.runtime.bootstrap import SessionOptions

    messages: queue.Queue[object] = queue.Queue()
    workers = GuiWorkers(messages, EnvironmentOptions(), SessionOptions(live=False))  # type: ignore[arg-type]
    try:
        workers._applications_published()
        workers._applications_published()
        assert [type(m) for m in list(messages.queue)] == [ApplicationsPublishedMsg]
        workers.acknowledge_applications_publication()
        workers._applications_published()
        assert len(messages.queue) == 2
    finally:
        workers.shutdown()
