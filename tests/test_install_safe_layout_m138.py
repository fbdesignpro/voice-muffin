# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M138 integrated layout: the application folder stays read-only, personal choices survive.

Runs the GUI workers, the configuration loader and the bundle verifier against
temporary application folders with tiny synthetic model trees. The personal
data folder is the per-test LOCALAPPDATA from conftest. Model constructors are
replaced; the lookups, settings files and verifier stages are real.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import sys
import threading
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.model_fakes import complete_model_tree
from tests.test_gui_workers_m103 import _FakeBuilder, _FakeHotkeyFactory, _wait_for
from voice_muffin.core.config import load_settings, locate_default_config
from voice_muffin.core.model_paths import ModelSearchRoots
from voice_muffin.core.startup_evidence import render_lines
from voice_muffin.core.user_data import data_root_path, user_data_dir, user_settings_path
from voice_muffin.devtools.build_release import (
    _replace_portable_whisper_settings,
    replace_quality_model_setting,
)
from voice_muffin.gui.model_config import ConfigChangedError, prepare_quality_model_change
from voice_muffin.gui.preferences import GuiPreferences, load_gui_preferences, save_gui_preferences
from voice_muffin.gui.presenter import (
    GuiMessage,
    QualityModelReloadedMsg,
    SessionReadyMsg,
    SessionStoppedMsg,
)
from voice_muffin.gui.run_diagnostics import GuiRunDiagnostics
from voice_muffin.gui.workers import GuiWorkers
from voice_muffin.platform.windows import portable_entry
from voice_muffin.runtime import bootstrap
from voice_muffin.runtime.bootstrap import (
    EnvironmentOptions,
    SessionOptions,
    close_runtime_environment,
    load_runtime_environment,
)

_SHIPPED = tomllib.loads(locate_default_config().read_text("utf-8"))
_MODELS = _SHIPPED["models"]
_SMALL = _MODELS["vosk_small_path"]
_BIG = _MODELS["vosk_big_path"]
_BASE = _MODELS["whisper_base_path"]
_WHISPER_SMALL = _MODELS["whisper_small_path"]
_PROVIDERS = {_SMALL: "vosk", _BIG: "vosk", _BASE: "whisper", _WHISPER_SMALL: "whisper"}
_STARTING_MODEL = _MODELS["quality_model"]
_TIMEOUT = 30.0


# --- Observation -----------------------------------------------------------------

_WATCHES: list[tuple[str, bool, list[tuple[str, str]]]] = []
_HOOK_INSTALLED = False
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_MUTATING_EVENTS = {
    "os.rename", "os.remove", "os.rmdir", "os.mkdir", "os.link", "os.symlink",
    "os.truncate", "os.chmod", "os.utime", "shutil.rmtree", "shutil.copyfile",
    "tempfile.mkstemp", "tempfile.mkdtemp",
}
_READING_EVENTS = {"os.listdir", "os.scandir"}


def _normalized(value: object) -> str | None:
    if isinstance(value, int) or value is None:
        return None
    try:
        return os.path.normcase(os.path.abspath(os.fsdecode(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _inside(path: str | None, root: str) -> bool:
    return path is not None and (path == root or path.startswith(root + os.sep))


def _audit(event: str, args: tuple[Any, ...]) -> None:
    # Audit hooks cannot be removed; this one is inert while nothing is watched.
    if not _WATCHES:
        return
    if event == "open":
        path, mode, flags = (args + (None, None, None))[:3]
        writing = (isinstance(mode, str) and any(char in mode for char in "wax+")) or (
            isinstance(flags, int) and bool(flags & _WRITE_FLAGS)
        )
        candidates = [path]
    elif event in _MUTATING_EVENTS:
        writing, candidates = True, list(args[:2])
    elif event in _READING_EVENTS:
        writing, candidates = False, list(args[:1])
    else:
        return
    for root, include_reads, seen in tuple(_WATCHES):
        if not writing and not include_reads:
            continue
        for candidate in candidates:
            normalized = _normalized(candidate)
            if _inside(normalized, root):
                seen.append((event, normalized or ""))


@contextmanager
def _watch(root: Path, *, reads: bool = False) -> Iterator[list[tuple[str, str]]]:
    """Record every write under `root` (and every read when `reads`), from any thread."""

    global _HOOK_INSTALLED
    if not _HOOK_INSTALLED:
        sys.addaudithook(_audit)
        _HOOK_INSTALLED = True
    seen: list[tuple[str, str]] = []
    entry = (os.path.normcase(os.path.abspath(root)), reads, seen)
    _WATCHES.append(entry)
    try:
        yield seen
    finally:
        _WATCHES.remove(entry)


def _probe_trap(
    monkeypatch: pytest.MonkeyPatch, root: Path, seen: list[tuple[str, str]]
) -> None:
    """Record metadata probes under `root`, which audit events do not cover."""

    normalized_root = os.path.normcase(os.path.abspath(root))

    def wrap(owner: Any, name: str) -> None:
        original: Callable[..., Any] = getattr(owner, name)

        def probe(path: Any, *args: Any, **kwargs: Any) -> Any:
            normalized = _normalized(path)
            if _inside(normalized, normalized_root):
                seen.append((f"{owner.__name__}.{name}", normalized or ""))
            return original(path, *args, **kwargs)

        monkeypatch.setattr(owner, name, probe)

    for name in ("stat", "lstat"):
        wrap(os, name)
    for name in ("exists", "lexists", "isdir", "isfile", "islink", "realpath"):
        wrap(os.path, name)


def _tree(root: Path) -> dict[str, bytes | None]:
    """Every entry below `root` by relative path; directories map to None."""

    entries: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        entries[relative] = None if path.is_dir() else path.read_bytes()
    return entries


# --- Fixtures ----------------------------------------------------------------------


def _application(
    root: Path,
    *,
    trees: tuple[str, ...] = (_SMALL, _BIG, _BASE, _WHISPER_SMALL),
    edit: Callable[[str], str] | None = None,
) -> Path:
    """A temporary application folder: the shipped config folder plus synthetic models."""

    shutil.copytree(_SOURCE_CONFIG, root / "config")
    if edit is not None:
        config = root / "config" / "default.toml"
        config.write_bytes(edit(config.read_bytes().decode("utf-8")).encode("utf-8"))
    for relative in trees:
        complete_model_tree(root / relative, _PROVIDERS[relative])
    return root


_SOURCE_CONFIG = locate_default_config().resolve().parent


class _Loads:
    """Stand-in constructors that record the tree each load was handed."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.paths: list[Path] = []
        monkeypatch.setattr(bootstrap, "load_vosk_model", self._load)
        monkeypatch.setattr(bootstrap, "load_whisper_quality_model", self._load)

    def _load(self, config: object, *, model_path: Path | None = None, **_options: object) -> object:
        del config
        assert model_path is not None, "every runtime load must name its resolved tree"
        self.paths.append(model_path)
        return object()


def _options(application: Path) -> EnvironmentOptions:
    return EnvironmentOptions(
        config_path=Path("config/default.toml"),
        settings_path=user_settings_path(),
        model_roots=ModelSearchRoots(application=application, user=user_data_dir()),
    )


def _workers(
    messages: queue.Queue[GuiMessage],
    application: Path,
    compose: Callable[..., Any],
) -> GuiWorkers:
    return GuiWorkers(
        messages,
        _options(application),
        SessionOptions(live=False),
        environment_composer=compose,
        session_builder=_FakeBuilder(),
        hotkey_factory=_FakeHotkeyFactory(),
    )


def _stages(data_root: Path) -> list[Path]:
    return sorted(data_root.glob(".settings.toml.*.tmp")) if data_root.is_dir() else []


def _switch_target() -> str:
    return "vosk-big" if _STARTING_MODEL != "vosk-big" else "whisper-base"


# --- The four named cases --------------------------------------------------------------


@pytest.mark.parametrize("outcome", ("committed", "restored"))
def test_switch_preserves_application_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    application = _application(tmp_path / "Voice Muffin app")
    monkeypatch.chdir(application)
    before = _tree(application)
    loads = _Loads(monkeypatch)
    data_root = data_root_path()
    target = _switch_target()
    candidate_checked: list[bool] = []

    def compose(config: Any, options: EnvironmentOptions, progress: Any) -> Any:
        if config.models.quality_model == target:
            # The candidate runs while only the stage exists; nothing is published.
            assert not user_settings_path().exists()
            assert len(_stages(data_root)) == 1
            candidate_checked.append(True)
            if outcome == "restored":
                raise RuntimeError("candidate model failed to load")
        return bootstrap.compose_runtime_environment(config, options, progress)

    messages: queue.Queue[GuiMessage] = queue.Queue()
    with _watch(application) as writes:
        diagnostics = GuiRunDiagnostics()
        diagnostics.start(Path("config/default.toml"), live=False)
        try:
            workers = _workers(messages, application, compose)
            assert workers.bootstrap()
            _wait_for(messages, SessionReadyMsg, timeout=_TIMEOUT)
            save_gui_preferences(GuiPreferences(auto_start=True))
            diagnostics.record("m138_probe", note="diagnostics write")
            assert workers.settings is not None and workers.settings.state == "absent"

            prepared = prepare_quality_model_change(
                workers.settings, target, data_root=user_data_dir()
            )
            assert workers.reload_quality_model(prepared)
            reloaded, _ = _wait_for(messages, QualityModelReloadedMsg, timeout=_TIMEOUT)
            assert workers.shutdown()
            _wait_for(messages, SessionStoppedMsg, timeout=_TIMEOUT)
        finally:
            diagnostics.close()

    assert candidate_checked == [True]
    assert writes == []
    assert _tree(application) == before
    assert _stages(data_root) == []
    assert load_gui_preferences().auto_start
    assert all(application in path.parents for path in loads.paths)
    if outcome == "committed":
        assert not reloaded.restored
        assert tomllib.loads(user_settings_path().read_text("utf-8")) == {
            "models": {"quality_model": target}
        }
    else:
        assert reloaded.restored
        assert reloaded.bundle_display.quality_model_id == _STARTING_MODEL
        assert not user_settings_path().exists()


@pytest.mark.parametrize("change", ("created", "changed", "deleted"))
def test_concurrent_overlay_edit_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    application = _application(tmp_path / "app")
    monkeypatch.chdir(application)
    loads = _Loads(monkeypatch)
    settings = user_settings_path()
    if change != "created":
        settings.parent.mkdir(parents=True, exist_ok=True)
        settings.write_bytes(b"# mine\n[whisper]\nbeam_size = 2\n")
    winner = b"# another writer\n[whisper]\nbeam_size = 3\n"
    target = _switch_target()
    paused = threading.Event()

    def compose(config: Any, options: EnvironmentOptions, progress: Any) -> Any:
        if config.models.quality_model == target:
            # Paused after staging: another writer changes the file meanwhile.
            paused.set()
            if change == "deleted":
                settings.unlink()
            else:
                settings.write_bytes(winner)
        return bootstrap.compose_runtime_environment(config, options, progress)

    messages: queue.Queue[GuiMessage] = queue.Queue()
    workers = _workers(messages, application, compose)
    assert workers.bootstrap()
    _wait_for(messages, SessionReadyMsg, timeout=_TIMEOUT)
    before_switch = list(loads.paths)
    prepared = prepare_quality_model_change(workers.settings, target, data_root=user_data_dir())

    assert workers.reload_quality_model(prepared)
    reloaded, _ = _wait_for(messages, QualityModelReloadedMsg, timeout=_TIMEOUT)

    assert paused.is_set()
    assert reloaded.restored
    assert reloaded.error_text is not None
    assert f"was {change} during model reload" in reloaded.error_text
    if change == "deleted":
        assert not settings.exists()
    else:
        assert settings.read_bytes() == winner
    assert workers.environment is not None
    assert workers.environment.config.models.quality_model == _STARTING_MODEL
    # Restoration reloads the exact trees the previous runtime used.
    assert loads.paths[-len(before_switch):] == before_switch
    assert _stages(data_root_path()) == []
    assert workers.shutdown()
    _wait_for(messages, SessionStoppedMsg, timeout=_TIMEOUT)


def test_two_cooperating_commits_from_one_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    application = _application(tmp_path / "app")
    monkeypatch.chdir(application)
    snapshot = load_settings(Path("config/default.toml"), overlay_path=user_settings_path())
    choices = [model for model in ("vosk-big", "whisper-base", "whisper-small")
               if model != _STARTING_MODEL][:2]
    prepared = [
        prepare_quality_model_change(snapshot, model, data_root=user_data_dir())
        for model in choices
    ]
    barrier = threading.Barrier(len(prepared))
    results: dict[str, BaseException | None] = {}

    def commit(change: Any, model: str) -> None:
        barrier.wait(timeout=5)
        try:
            change.commit()
        except BaseException as exc:  # noqa: BLE001
            results[model] = exc
        else:
            results[model] = None

    threads = [
        threading.Thread(target=commit, args=(change, model))
        for change, model in zip(prepared, choices, strict=True)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    for change in prepared:
        change.discard()

    winners = [model for model, error in results.items() if error is None]
    losers = [error for error in results.values() if error is not None]
    assert len(winners) == 1
    assert len(losers) == 1 and isinstance(losers[0], ConfigChangedError)
    assert tomllib.loads(user_settings_path().read_text("utf-8")) == {
        "models": {"quality_model": winners[0]}
    }
    assert _stages(data_root_path()) == []


def test_replacement_preserves_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = user_data_dir()
    # The chosen model lives only in personal data, as a later download would.
    complete_model_tree(data_root / _BIG, "vosk")
    old = _application(tmp_path / "app-1.0", trees=(_SMALL, _BASE, _WHISPER_SMALL))
    monkeypatch.chdir(old)
    loads = _Loads(monkeypatch)
    snapshot = load_settings(Path("config/default.toml"), overlay_path=user_settings_path())
    prepare_quality_model_change(snapshot, "vosk-big", data_root=data_root).commit()
    save_gui_preferences(GuiPreferences(auto_start=True, show_input_level=True))
    runtime_sentinel = data_root / "runtimes" / "marker.txt"
    runtime_sentinel.parent.mkdir()
    runtime_sentinel.write_bytes(b"runtime")
    shipped_beam = _SHIPPED["whisper"]["beam_size"]
    new_beam = shipped_beam + 1

    # Close A and replace it with B, whose base changes an inherited setting.
    monkeypatch.chdir(tmp_path)
    shutil.rmtree(old)
    new = _application(
        tmp_path / "app-1.1",
        trees=(_SMALL, _BASE, _WHISPER_SMALL),
        edit=lambda text: text.replace(
            f"beam_size = {shipped_beam}\n", f"beam_size = {new_beam}\n", 1
        ),
    )
    monkeypatch.chdir(new)
    progress: list[Any] = []

    environment = load_runtime_environment(_options(new), progress.append)
    try:
        assert environment.config.whisper.beam_size == new_beam
        assert environment.config.models.quality_model == "vosk-big"
        assert environment.settings is not None and environment.settings.state == "applied"
        selection = environment.model_selection
        assert selection is not None and selection.quality is not None
        assert selection.quality.path == data_root / _BIG
        assert selection.quality.selected is not None
        assert selection.quality.selected.origin == "user"
        assert selection.immediate.path == new / _SMALL
        assert data_root / _BIG in loads.paths
        evidence = render_lines(record for report in progress for record in report.evidence)
        assert evidence
        assert not any(str(old) in line for line in evidence)
        assert not any(str(old) in str(path) for path in loads.paths)
    finally:
        close_runtime_environment(environment)
    assert user_settings_path().read_bytes().count(b"app-1.0") == 0
    preferences = load_gui_preferences()
    assert preferences.auto_start and preferences.show_input_level
    assert runtime_sentinel.read_bytes() == b"runtime"


@pytest.mark.parametrize("bundle", ("complete", "damaged"))
def test_verifier_ignores_personal_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bundle: str
) -> None:
    profile = data_root_path()
    _populate_profile(profile)
    profile_before = _tree(profile)
    root = _application(
        tmp_path / "bundle",
        trees=(_SMALL, _BASE),
        edit=lambda text: _replace_portable_whisper_settings(
            replace_quality_model_setting(text, "whisper-base")
        ),
    )
    if bundle == "damaged":
        (root / _BASE / "model.bin").unlink()
    monkeypatch.chdir(root)
    loads = _Loads(monkeypatch)
    monkeypatch.setattr(
        portable_entry, "_bundled_openmp", lambda bundle_root: bundle_root / "vcomp140.dll"
    )
    lock_files_before = sorted(profile.parent.glob(".voice-muffin-data-*.lock"))
    probes: list[tuple[str, str]] = []
    # The trap starts at LOCALAPPDATA so the data lock file beside the profile counts too.
    _probe_trap(monkeypatch, profile.parent, probes)

    # Each stage called directly, as the release step's unit checks do.
    with _watch(profile.parent, reads=True) as direct_accesses:
        if bundle == "complete":
            config = portable_entry._verify_config(root)
            models = portable_entry._verify_models_and_packs(root)
            assert config["quality_model_id"] == "whisper-base"
            assert config["availability"]["whisper-small"]["available"] is False
            assert models["command_specs"] > 0
        else:
            with pytest.raises(ValueError, match="packaged recognition settings differ"):
                portable_entry._verify_config(root)
            with pytest.raises(RuntimeError, match="did not load"):
                portable_entry._verify_models_and_packs(root)
    # Not even the shared lifetime lock resolves or creates anything at the real profile.
    assert direct_accesses == []
    assert probes == []

    # The shipped dispatch, which also moves that lock to a temporary profile.
    _stub_other_checks(monkeypatch)
    monkeypatch.setattr(portable_entry, "bundle_root", lambda: root)
    report = tmp_path / "reports" / "verification.json"
    with _watch(profile.parent, reads=True) as dispatch_accesses:
        exit_code = portable_entry.main(["--verify-bundle", str(report)])

    assert exit_code == (0 if bundle == "complete" else 1)
    checks = {check["name"]: check["status"] for check in json.loads(report.read_text())["checks"]}
    expected = "passed" if bundle == "complete" else "failed"
    assert checks["packaged_config"] == expected
    assert checks["models_and_command_packs"] == expected
    # Through the dispatch, neither stage even looks at the personal profile.
    assert dispatch_accesses == []
    assert probes == []
    assert Path(os.environ["LOCALAPPDATA"]) == profile.parent
    assert _tree(profile) == profile_before
    assert sorted(profile.parent.glob(".voice-muffin-data-*.lock")) == lock_files_before
    assert loads.paths and all(root in path.parents for path in loads.paths)


def _populate_profile(profile: Path) -> None:
    """A full profile that would change the verifier's answer if it were consulted."""

    files = {
        "settings.toml": (
            b'[models]\nquality_model = "whisper-small"\n[whisper]\ndevice = "cuda"\n'
        ),
        "commands/commands.json": b"{ broken",
        "transcription/punctuation.json": b"{ broken",
        "lexicon/vocabulary.json": b"{ broken",
        "applications/application-settings.json": b"{ broken",
        "runtimes/cuda/marker.txt": b"runtime",
    }
    for relative, data in files.items():
        path = profile / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for relative in (_SMALL, _BASE, _WHISPER_SMALL):
        complete_model_tree(profile / relative, _PROVIDERS[relative])


def _stub_other_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "_verify_velopack",
        "_verify_frozen_runtime",
        "_verify_bundle_layout",
        "_verify_decoder",
        "_verify_comtypes",
        "_verify_gui_dependencies",
        "_verify_portaudio",
        "_verify_native_hooks",
        "_verify_phonetics",
    ):
        monkeypatch.setattr(portable_entry, name, lambda *_args: {})
