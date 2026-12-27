# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The manager's problem list: every agreed situation, its words, and its ways out (M133)."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from itertools import count
from pathlib import Path
from typing import Any, cast

import pytest

from tests.m133_helpers import (
    LetterProvider,
    ManagerHarness,
    homophone,
    learn,
    linked,
)
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.core.config import load_config
from voice_muffin.gui.authoring_host import AuthoringHost, AuthoringResult, AuthoringSourceError
from voice_muffin.gui.error_reporting import open_file
from voice_muffin.gui.manager.model import RecordRef
from voice_muffin.gui.manager.presenter import ManagerPresenter
from voice_muffin.gui.manager.problems import Problem, describe_load_failure
from voice_muffin.lexicon.model import Pronunciation, UserReplacementEntry, VocabularyEntry
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.runtime.bootstrap import EnvironmentOptions
from voice_muffin.transcription.punctuation import SpokenPunctuationEntry
from voice_muffin.transcription.punctuation_store import PunctuationStore

FILES = {
    "vocabulary": "lexicon/vocabulary.json",
    "replacements": "lexicon/replacements.json",
    "punctuation": "transcription/punctuation.json",
    "corrections": "lexicon/corrections.json",
}
TABS = pytest.mark.parametrize("tab", list(FILES))


def config_file(root: Path, extra: str = "") -> Path:
    path = root / "config.toml"
    path.write_text(
        f'[lexicon]\ndata_dir = "{(root / "lexicon").as_posix()}"\n'
        f'[transcription]\npunctuation_user_dir = "{(root / "transcription").as_posix()}"\n{extra}',
        encoding="utf-8",
    )
    return path


def managed(root: Path, *, extra: str = "", failure: str = "") -> AuthoringService:
    """What the manager opens: an unusable punctuation document must not stop it."""

    config = load_config(config_file(root, extra), base_punctuation_only=True)
    return AuthoringService(
        config,
        LexiconStore.from_app_config(config),
        PunctuationStore.from_config(config.transcription),
        service_factory=lambda _config: PronunciationService(
            PhoneticsConfig(), provider=LetterProvider(failure)
        ),
    )


def filled(root: Path) -> Path:
    """One entry in each of the four files."""

    service = managed(root)
    service.store.save_vocabulary_entry(
        VocabularyEntry(
            "v_word", "Word",
            pronunciations=(Pronunciation("auto", "Word", ("w",), "letters:1"),),
        )
    )
    service.store.save_user_replacement(UserReplacementEntry("ur_a", ("a b",), "AB"))
    service.punctuation.save(
        SpokenPunctuationEntry("arrow", ("right arrow",), "->", "policy", "policy")
    )
    learn(service, homophone("write", "right"))
    learn(service, linked("wurd", "v_word", "Word"))
    assert service.store.close()
    return root


def change(path: Path, **changes: Any) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw.update(changes)
    path.write_text(json.dumps(raw), encoding="utf-8")


def opened(root: Path, tab: str, **kwargs: Any) -> ManagerHarness:
    h = ManagerHarness(managed(root, **kwargs))
    # Only the problem under test: nothing here is waiting to be applied.
    h.active_digest = None
    h.presenter.refresh()
    h.run()
    h.presenter.select_tab(cast(Any, tab))
    return h


def labels(problem: Problem) -> list[str]:
    return [value.label for value in problem.actions]


def do(h: ManagerHarness, action_id: str, problem: Problem | None = None) -> None:
    chosen = problem or h.presenter.problems()[0]
    action = next(value for value in chosen.actions if value.id == action_id)
    h.presenter.run_problem_action(chosen, action)
    h.run()


def only(h: ManagerHarness) -> Problem:
    (problem,) = h.presenter.problems()
    return problem


def test_nothing_wrong_shows_nothing(tmp_path: Path) -> None:
    h = opened(filled(tmp_path), "vocabulary")
    assert h.presenter.problems() == ()
    assert not h.presenter.locked and h.presenter.problem() == ""


# -- a file that did not load ---------------------------------------------------------


@TABS
@pytest.mark.parametrize("content", [b"", b"{broken", b"\xff\xfe\x00bad\x80"])
def test_a_damaged_file_offers_to_be_opened_reloaded_or_started_over(
    tmp_path: Path, tab: str, content: bytes
) -> None:
    path = filled(tmp_path) / FILES[tab]
    path.write_bytes(content)
    h = opened(tmp_path, tab)
    problem = only(h)
    assert (problem.severity, problem.tab, problem.path) == ("error", tab, str(path))
    assert "damaged or empty" in problem.effect
    assert problem.detail
    assert labels(problem) == ["Open file", "Reload", "Start over"]


@TABS
def test_another_versions_file_is_named_as_such(tmp_path: Path, tab: str) -> None:
    path = filled(tmp_path) / FILES[tab]
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["entries" if "entries" in raw else "replacements"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    problem = only(opened(tmp_path, tab))
    assert "another version" in problem.effect
    assert labels(problem) == ["Open file", "Reload", "Start over"]


@TABS
def test_another_languages_file_is_not_offered_for_editing(tmp_path: Path, tab: str) -> None:
    change(filled(tmp_path) / FILES[tab], locale="fr-FR")
    problem = only(opened(tmp_path, tab))
    assert "another language" in problem.effect
    assert labels(problem) == ["Open folder", "Reload", "Start over"]


@pytest.mark.parametrize(
    ("tab", "changes"),
    [
        ("vocabulary", {"entries": {"v": {"category": "gone", "written": "V"}}}),
        ("replacements", {"replacements": {
            "ur_a": {"category": "general", "forms": ["a b"], "written": "A"},
            "ur_b": {"category": "general", "forms": ["A B"], "written": "B"},
        }}),
        ("punctuation", {"entries": {
            "one": {"category": "general", "spoken": ["x y"], "output": "!",
                    "join_left": "join", "join_right": "join"},
            "two": {"category": "general", "spoken": ["x y"], "output": "?",
                    "join_left": "join", "join_right": "join"},
        }}),
    ],
)
def test_one_bad_entry_says_the_whole_file_is_unused(
    tmp_path: Path, tab: str, changes: dict[str, Any]
) -> None:
    change(filled(tmp_path) / FILES[tab], **changes)
    problem = only(opened(tmp_path, tab))
    assert "not valid, so none of it is used" in problem.effect
    assert labels(problem) == ["Open file", "Reload", "Start over"]


@pytest.mark.parametrize(
    ("tab", "changes"),
    [
        ("replacements", {"overrides": {"three_d": {"forms": ["et cetera"], "written": "x"}}}),
        ("punctuation", {"entries": {
            "mine": {"category": "general", "spoken": ["comma"], "output": "!",
                     "join_left": "join", "join_right": "join"},
        }}),
    ],
)
def test_a_clash_with_a_built_in_entry_is_not_called_the_users_mistake(
    tmp_path: Path, tab: str, changes: dict[str, Any]
) -> None:
    change(filled(tmp_path) / FILES[tab], **changes)
    problem = only(opened(tmp_path, tab))
    assert "no longer fits with the built-in entries" in problem.effect
    assert "ambiguous" in problem.detail


@TABS
def test_a_locked_file_is_never_offered_to_be_emptied(
    tmp_path: Path, tab: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    filled(tmp_path)
    path = tmp_path / FILES[tab]
    original = path.read_bytes()
    read = Path.read_text

    def denied(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == path:
            raise PermissionError("held by another program")
        return read(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", denied)
        h = opened(tmp_path, tab)
        problem = only(h)
        assert "Another program may be using it" in problem.effect
        assert labels(problem) == ["Reload"]
    do(h, "reload")
    assert h.presenter.problems() == ()
    assert not h.presenter.locked
    assert path.read_bytes() == original


def test_punctuation_says_whether_voice_muffin_can_still_load(tmp_path: Path) -> None:
    (filled(tmp_path) / FILES["punctuation"]).write_text("{", encoding="utf-8")
    h = opened(tmp_path, "punctuation")
    assert "cannot load until this is fixed" in only(h).effect
    h.active_digest = "f" * 64
    assert "keeps the punctuation it started with" in only(h).effect


# -- a locked tab, and the ways out of it -------------------------------------------------


@TABS
def test_nothing_on_a_locked_tab_can_be_saved(tmp_path: Path, tab: str) -> None:
    path = filled(tmp_path) / FILES[tab]
    path.write_text("{", encoding="utf-8")
    h = opened(tmp_path, tab)
    p = h.presenter
    assert p.locked
    p.add()
    # Not even a draft is started, when nothing could ever save it.
    assert p.current.draft is None
    p.create_category("Mine")
    if tab == "punctuation":
        # Built-in rows are still listed: to look at, not to change.
        ref = RecordRef("punctuation", "base", "comma")
        p.select(ref)
        p.edit("output", "!")
        p.run_action("disable")
        p.move_entry(ref, "general")
        assert h.fields["output"] == ","
    p.save()
    assert not p.can_save
    assert h.pending.empty()
    assert path.read_text(encoding="utf-8") == "{"
    # The other tabs are as usable as before.
    other = "replacements" if tab == "vocabulary" else "vocabulary"
    p.select_tab(cast(Any, other))
    assert not p.locked
    p.add()
    assert p.current.draft is not None


def test_a_draft_open_when_its_file_breaks_is_kept_and_cannot_be_saved(tmp_path: Path) -> None:
    path = filled(tmp_path) / FILES["vocabulary"]
    h = opened(tmp_path, "vocabulary")
    good = path.read_bytes()
    h.presenter.add()
    h.presenter.edit("written", "Mine")
    path.write_text("{", encoding="utf-8")
    h.presenter.reload_files()
    h.run()
    assert not h.presenter.can_save
    h.presenter.save()
    # The store would refuse it too; the manager does not even ask.
    assert h.pending.empty()
    assert h.fields["written"] == "Mine" and h.presenter.dirty
    assert path.read_text(encoding="utf-8") == "{"
    path.write_bytes(good)
    do(h, "reload")
    h.presenter.save()
    h.run()
    assert h.presenter.state.status == "Saved."


@TABS
def test_starting_over_keeps_the_old_file_and_opens_the_tab(tmp_path: Path, tab: str) -> None:
    path = filled(tmp_path) / FILES[tab]
    path.write_text("{old", encoding="utf-8")
    h = opened(tmp_path, tab)
    start_over = only(h).actions[-1]
    assert path.name in start_over.confirm and "backup" in start_over.confirm
    do(h, "start_over")
    assert "could not be loaded" not in "".join(v.title for v in h.presenter.problems())
    assert not h.presenter.locked
    backup = path.with_name(f"{path.name}.bak")
    assert backup.read_text(encoding="utf-8") == "{old"
    assert backup.name in h.presenter.state.status
    assert managed(tmp_path).store.snapshot().load_errors == ()


def test_starting_over_with_no_words_keeps_what_was_learned_for_them(tmp_path: Path) -> None:
    (filled(tmp_path) / FILES["vocabulary"]).write_text("{", encoding="utf-8")
    h = opened(tmp_path, "vocabulary")
    # While the whole file is unreadable, its own problem is the only one.
    assert only(h).id == "load:vocabulary"
    do(h, "start_over")
    problem = only(h)
    assert problem.severity == "attention" and "lost its word" in problem.title
    do(h, "show_unavailable")
    assert h.presenter.state.active == "corrections"
    shown = [row.label for group in h.presenter.current.items.groups() for row in group.rows]
    assert shown == ["wurd → Word"]
    # Adding the word again is all it takes.
    h.presenter.select_tab("vocabulary")
    h.presenter.add()
    h.presenter.edit("written", "Word")
    h.presenter.save()
    h.run()
    assert h.presenter.problems() == ()


def test_a_start_over_that_fails_is_reported_and_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = filled(tmp_path) / FILES["vocabulary"]
    path.write_text("{", encoding="utf-8")
    h = opened(tmp_path, "vocabulary")
    with monkeypatch.context() as patch:
        patch.setattr(
            "voice_muffin.lexicon.store.write_backup",
            lambda _path: (_ for _ in ()).throw(OSError("disk full")),
        )
        do(h, "start_over")
    assert "disk full" in h.presenter.state.status
    assert h.presenter.locked and path.read_text(encoding="utf-8") == "{"


def test_an_action_the_list_no_longer_offers_does_nothing(tmp_path: Path) -> None:
    path = filled(tmp_path) / FILES["vocabulary"]
    good = path.read_bytes()
    path.write_text("{", encoding="utf-8")
    h = opened(tmp_path, "vocabulary")
    outdated = only(h)
    path.write_bytes(good)
    do(h, "reload")
    h.presenter.run_problem_action(outdated, outdated.actions[-1])
    assert h.pending.empty()
    assert path.read_bytes() == good


@pytest.mark.parametrize("action", ["promote", "sounds_like"])
def test_a_correction_is_not_sent_to_a_locked_tab(tmp_path: Path, action: str) -> None:
    target = "replacements" if action == "promote" else "vocabulary"
    (filled(tmp_path) / FILES[target]).write_text("{", encoding="utf-8")
    h = opened(tmp_path, "corrections")
    key = next(v.key for v in h.service.store.corrections() if v.heard == "write")
    h.presenter.select(RecordRef("corrections", "learned", key))
    h.presenter.run_action(action)
    if action == "sounds_like":
        h.presenter.add_sounds_like(key, "v_word")
    h.run()
    assert h.presenter.state.active == "corrections"
    assert "until its problem is solved" in h.presenter.state.status


# -- what only needs attention ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("tab", "changes"),
    [("replacements", {"disabled": ["gone"]}), ("punctuation", {"disabled": ["gone"]})],
)
def test_a_change_to_a_missing_built_in_can_be_removed(
    tmp_path: Path, tab: str, changes: dict[str, Any]
) -> None:
    path = filled(tmp_path) / FILES[tab]
    change(path, **changes)
    h = opened(tmp_path, tab)
    problem = only(h)
    assert problem.severity == "attention" and "'gone'" in problem.title
    assert labels(problem) == ["Remove that change", "Open file", "Reload"]
    # Nothing else is affected, so the tab stays open to edits.
    assert not h.presenter.locked
    do(h, "remove_stale")
    assert h.presenter.problems() == ()
    assert json.loads(path.read_text(encoding="utf-8"))["disabled"] == []


def test_saved_punctuation_waiting_for_apply_is_no_problem_until_apply_fails(
    tmp_path: Path,
) -> None:
    h = ManagerHarness(managed(filled(tmp_path)))
    assert h.presenter.state.apply == "unapplied"
    assert h.presenter.problems() == ()
    h.presenter.apply()
    assert h.apply_requests == 1
    h.presenter.applied("ConfigBootstrapError: broken pack")
    h.run()
    problem = only(h)
    assert "could not be applied" in problem.title
    assert problem.detail == "ConfigBootstrapError: broken pack"


def test_unsaved_learned_corrections_can_be_saved_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = opened(filled(tmp_path), "vocabulary")
    store = h.service.store
    with monkeypatch.context() as patch:
        patch.setattr(
            "voice_muffin.lexicon.corrections_store.write_json_document",
            lambda *_a: (_ for _ in ()).throw(OSError("disk full")),
        )
        learn(h.service, homophone("their", "there"))
        store.flush(3)
        h.presenter.published()
        h.run()
        # Listed whatever tab is open; it used to be visible on one only.
        problem = only(h)
        assert problem.tab == "corrections" and "disk full" in problem.detail
        do(h, "retry_save")
        assert "disk full" in h.presenter.state.status
    do(h, "retry_save")
    assert h.presenter.problems() == ()
    assert "there" in store.corrections_path.read_text(encoding="utf-8")


def test_missing_phones_can_be_generated_after_the_provider_recovers(tmp_path: Path) -> None:
    root = filled(tmp_path)
    managed(root).store.save_vocabulary_entry(
        VocabularyEntry("v_new", "Fresh", pronunciations=(Pronunciation("auto", "Fresh"),))
    )
    h = opened(root, "vocabulary", failure="espeak is missing")
    problem = only(h)
    assert "1 custom word has no phones" in problem.title
    assert problem.detail == ""
    do(h, "retry_phones")
    assert "espeak is missing" in h.presenter.state.status
    assert "espeak is missing" in only(h).detail
    # A failed provider never recovers by itself, so the retry asks a new one.
    h.service._service_factory = lambda _config: PronunciationService(
        PhoneticsConfig(), provider=LetterProvider()
    )
    do(h, "retry_phones")
    assert h.presenter.problems() == ()


def test_a_reset_of_learned_counts_is_told_once_with_its_backup(tmp_path: Path) -> None:
    path = filled(tmp_path) / FILES["corrections"]
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["counting_basis"]["near_window_tokens"] += 1
    path.write_text(json.dumps(raw), encoding="utf-8")
    h = opened(tmp_path, "vocabulary")
    problem = only(h)
    assert problem.title == "Learned counts were reset"
    assert "near_window_tokens" in problem.effect
    assert Path(problem.path).is_file() and ".bak" in problem.path
    assert labels(problem) == ["Open backup folder", "Dismiss"]
    do(h, "dismiss")
    assert h.presenter.problems() == ()


def test_a_reset_that_could_not_be_written_locks_the_tab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = filled(tmp_path) / FILES["corrections"]
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["counting_basis"]["near_window_tokens"] += 1
    path.write_text(json.dumps(raw), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(
            "voice_muffin.lexicon.corrections_store.write_backup",
            lambda _path: (_ for _ in ()).throw(OSError("disk full")),
        )
        h = opened(tmp_path, "corrections")
        problem = only(h)
        assert labels(problem) == ["Reload", "Open folder"]
        assert "disk full" in problem.detail
        assert h.presenter.locked
    do(h, "reload")
    assert only(h).title == "Learned counts were reset"
    assert not h.presenter.locked


def test_a_reset_waiting_for_learning_does_not_offer_a_useless_retry(tmp_path: Path) -> None:
    path = filled(tmp_path) / FILES["corrections"]
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["counting_basis"]["near_window_tokens"] += 1
    path.write_text(json.dumps(raw), encoding="utf-8")
    problem = only(
        opened(tmp_path, "corrections", extra="[lexicon.learning]\nenabled = false\n")
    )
    assert "learning is turned on" in problem.effect
    assert labels(problem) == ["Open folder"]


def test_too_many_learned_corrections_names_both_numbers(tmp_path: Path) -> None:
    h = opened(
        filled(tmp_path), "vocabulary", extra="[lexicon.learning]\nmax_entries = 1\n"
    )
    problem = only(h)
    assert "2 are stored and the limit is 1" in problem.effect
    assert labels(problem) == ["Dismiss"]


def test_a_dismissal_outlives_the_window_and_covers_only_that_problem(tmp_path: Path) -> None:
    dismissed: set[str] = set()
    h = opened(filled(tmp_path), "vocabulary", extra="[lexicon.learning]\nmax_entries = 1\n")
    for _ in range(2):
        h.presenter = ManagerPresenter(h._submit, dismissed=dismissed)
        h.presenter.open()
        h.run()
        if not dismissed:
            do(h, "dismiss")
        assert h.presenter.problems() == ()
    (tmp_path / FILES["vocabulary"]).write_text("{", encoding="utf-8")
    h.presenter.reload_files()
    h.run()
    assert only(h).id == "load:vocabulary"


def test_errors_are_listed_before_what_only_needs_attention(tmp_path: Path) -> None:
    root = filled(tmp_path)
    change(root / FILES["replacements"], disabled=["gone"])
    (root / FILES["punctuation"]).write_text("{", encoding="utf-8")
    severities = [v.severity for v in opened(root, "vocabulary").presenter.problems()]
    assert severities == ["error", "attention"]


# -- the manager cannot open at all ---------------------------------------------------------------


def hosted(config: Path) -> tuple[AuthoringHost, ManagerPresenter, Callable[[], None]]:
    """A manager over the real host, with no runtime: what it opens is what is on disk."""

    host = AuthoringHost(EnvironmentOptions(config_path=config), lambda: None)
    pending: deque[tuple[int, Callable[[AuthoringService], object]]] = deque()
    ids = count(1)

    def submit(action: Callable[[AuthoringService], object]) -> int:
        operation_id = next(ids)
        pending.append((operation_id, action))
        return operation_id

    presenter = ManagerPresenter(submit)
    presenter.open()

    def run() -> None:
        while pending:
            operation_id, action = pending.popleft()
            try:
                with host.service() as service:
                    result = AuthoringResult(operation_id, action(service))
            except Exception as exc:  # noqa: BLE001 -- as the worker reports it.
                result = AuthoringResult(operation_id, error=exc)
            presenter.on_result(result)

    run()
    return host, presenter, run


def test_a_broken_configuration_can_be_opened_and_retried(tmp_path: Path) -> None:
    config = config_file(filled(tmp_path))
    good = config.read_bytes()
    config.write_text("not = = toml", encoding="utf-8")
    _host, presenter, run = hosted(config)
    failure = presenter.state.load_failure
    assert failure is not None and failure.opens == "file" and not failure.waiting
    assert failure.path == str(config) and failure.detail
    config.write_bytes(good)
    presenter.retry()
    run()
    assert presenter.state.load_failure is None and presenter.data is not None


@pytest.mark.parametrize("name", ["replacements", "punctuation"])
@pytest.mark.parametrize("missing", [True, False])
def test_a_broken_built_in_catalog_opens_its_folder(
    tmp_path: Path, name: str, missing: bool
) -> None:
    folder = tmp_path / "catalog"
    if not missing:
        folder.mkdir()
        (folder / "x.yaml").write_text("x: [", encoding="utf-8")
    config = tmp_path / "config.toml"
    config.write_text(
        f'[lexicon]\ndata_dir = "{(tmp_path / "lexicon").as_posix()}"\n'
        f'[transcription]\n{name}_dir = "{folder.as_posix()}"\n'
        f'punctuation_user_dir = "{(tmp_path / "t").as_posix()}"\n',
        encoding="utf-8",
    )
    _host, presenter, _run = hosted(config)
    failure = presenter.state.load_failure
    assert failure is not None
    assert (failure.opens, Path(failure.path)) == ("folder", folder)


def test_a_runtime_still_loading_is_waited_for(tmp_path: Path) -> None:
    host, presenter, run = hosted(config_file(filled(tmp_path)))
    host.begin_handoff()
    presenter.data = None
    presenter.refresh()
    run()
    failure = presenter.state.load_failure
    assert failure is not None and failure.waiting and not failure.opens
    host.end_handoff()
    presenter.refresh()
    run()
    assert presenter.state.load_failure is None


def test_an_unexpected_failure_still_says_something() -> None:
    failure = describe_load_failure(RuntimeError("surprise"))
    assert failure.detail == "surprise" and not failure.opens
    source = AuthoringSourceError(Path("x"), ValueError("bad"), builtin=True)
    assert describe_load_failure(source).opens == "folder"


# -- opening a file -----------------------------------------------------------------------------------


def test_a_file_without_a_program_falls_back_to_notepad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "vocabulary.json"
    path.write_text("{", encoding="utf-8")
    opened_paths: list[str] = []
    open_file(path, opener=opened_paths.append)
    assert opened_paths == [str(path)]
    started: list[list[str]] = []
    monkeypatch.setattr("voice_muffin.gui.error_reporting.subprocess.Popen", started.append)

    class NoAssociation(OSError):
        winerror = 1155

    def none(_path: str) -> None:
        raise NoAssociation("no application is associated")

    open_file(path, opener=none)
    assert started == [["notepad.exe", str(path)]]

    def denied(_path: str) -> None:
        raise PermissionError("denied")

    with pytest.raises(PermissionError):
        open_file(path, opener=denied)
    with pytest.raises(FileNotFoundError):
        open_file(tmp_path / "gone.json", opener=opened_paths.append)
