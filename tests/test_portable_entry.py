# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

from voice_muffin.core.model_paths import ModelSearchRoots
from voice_muffin.core.user_data import data_root_for, data_root_path, user_settings_path
from voice_muffin.gui import __main__ as gui_entry
from voice_muffin.platform.windows import portable_entry


@pytest.mark.parametrize("source_license", [None, b"different license", b""])
def test_bundle_verifier_rejects_missing_or_different_source_license(
    tmp_path: Path, source_license: bytes | None,
) -> None:
    (tmp_path / "LICENSE").write_bytes(b"project license")
    (tmp_path / "sources").mkdir()
    with zipfile.ZipFile(tmp_path / "sources/voice-muffin.zip", "w") as archive:
        if source_license is not None:
            archive.writestr("LICENSE", source_license)
    with pytest.raises(ValueError, match="(?i)license"):
        portable_entry._verify_project_license(tmp_path)


def test_bundle_third_party_source_hash_is_checked(tmp_path: Path) -> None:
    from hashlib import sha256

    sources = tmp_path / "sources/third-party"
    sources.mkdir(parents=True)
    archive_file = sources / "fixture.tar.gz"
    archive_file.write_bytes(b"source archive")
    native = tmp_path / "_internal/vosk/libstdc++-6.dll"
    native.parent.mkdir(parents=True)
    native.write_bytes(b"reviewed DLL")
    cpu_dll = tmp_path / "_internal/ctranslate2/ctranslate2.dll"
    cpu_dll.parent.mkdir(parents=True)
    cpu_dll.write_bytes(b"CPU-only build")
    catalog = json.dumps({"archives": [{"filename": archive_file.name,
                                      "sha256": sha256(archive_file.read_bytes()).hexdigest()}],
                          "native_binary_hashes": {"vosk/libstdc++-6.dll":
                              sha256(native.read_bytes()).hexdigest()},
                          "ctranslate2_cpu_wheel": {"native_binary_hashes": {
                              "ctranslate2/ctranslate2.dll": sha256(cpu_dll.read_bytes()).hexdigest()}}}).encode()
    (sources / "manifest.json").write_bytes(catalog)
    with zipfile.ZipFile(tmp_path / "sources/voice-muffin.zip", "w") as archive:
        archive.writestr("packaging/windows/third-party-sources.json", catalog)
    portable_entry._verify_third_party_sources(tmp_path)
    archive_file.write_bytes(b"changed archive")
    with pytest.raises(ValueError, match="source checksum mismatch"):
        portable_entry._verify_third_party_sources(tmp_path)
    archive_file.write_bytes(b"source archive")
    native.write_bytes(b"replaced DLL")
    with pytest.raises(ValueError, match="native binary checksum mismatch"):
        portable_entry._verify_third_party_sources(tmp_path)
    native.write_bytes(b"reviewed DLL")
    # A PyPI CTranslate2 DLL (with Intel MKL) must not replace the reviewed CPU build.
    cpu_dll.write_bytes(b"PyPI build")
    with pytest.raises(ValueError, match="native binary checksum mismatch: ctranslate2/ctranslate2.dll"):
        portable_entry._verify_third_party_sources(tmp_path)


def test_gui_main_accepts_an_injected_default_config(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[Path, bool]] = []
    fake_shell = ModuleType("voice_muffin.gui.shell")
    fake_shell.launch = lambda *, config_path, live, **_options: calls.append((config_path, live))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "voice_muffin.gui.shell", fake_shell)

    portable_config = tmp_path / "config" / "default.toml"
    gui_entry.main(["--dry-run"], default_config_path=portable_config)

    assert calls == [(portable_config, False)]


@pytest.mark.parametrize(("argv", "expected"), [([], False), (["--show-home-diagnostics"], True)])
def test_gui_main_passes_the_engine_status_flag(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: bool,
) -> None:
    calls: list[bool] = []
    fake_shell = ModuleType("voice_muffin.gui.shell")
    fake_shell.launch = lambda *, show_home_diagnostics, **_options: calls.append(show_home_diagnostics)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "voice_muffin.gui.shell", fake_shell)

    gui_entry.main(argv)

    assert calls == [expected]


def _capture_launch(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []
    fake_shell = ModuleType("voice_muffin.gui.shell")
    fake_shell.launch = lambda **options: calls.append(options)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "voice_muffin.gui.shell", fake_shell)
    return calls


def test_gui_main_offers_acceleration_from_a_source_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls = _capture_launch(monkeypatch)
    monkeypatch.delattr(sys, "frozen", raising=False)
    gui_entry.main([], application_root=tmp_path)

    # Not only packaged builds; the separate decoder program exists only for Windows.
    assert [call["acceleration"] for call in calls] == [sys.platform == "win32"]


@pytest.mark.parametrize(("argv", "personal"), [([], True), (["--no-user-settings"], False)])
def test_gui_main_forwards_personal_settings_and_model_roots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str], personal: bool,
) -> None:
    calls = _capture_launch(monkeypatch)
    application = tmp_path / "Voice Muffin Ünïcode app"

    gui_entry.main(argv, application_root=application)

    (options,) = calls
    assert options["settings_path"] == (user_settings_path() if personal else None)
    assert options["model_roots"] == ModelSearchRoots(application=application, user=data_root_path())
    assert options["path_policy"] is None
    # Startup never creates the personal folder; the first save does.
    assert not data_root_path().exists()


def test_source_gui_roots_do_not_follow_the_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls = _capture_launch(monkeypatch)
    monkeypatch.chdir(tmp_path)

    gui_entry.main([])

    roots = calls[0]["model_roots"]
    assert isinstance(roots, ModelSearchRoots)
    assert roots.application.is_absolute()
    assert roots.application != tmp_path
    assert (roots.application / "config" / "default.toml").is_file()


@pytest.mark.skipif(sys.platform != "win32", reason="frozen Windows layouts only")
def test_frozen_gui_entry_checks_fixed_paths_and_passes_the_store_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from voice_muffin.platform.windows import install_layout

    calls = _capture_launch(monkeypatch)
    root = tmp_path / "install"
    (root / "current").mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        install_layout, "active_layout",
        install_layout.InstallLayout("installed", root, root / "current"),
    )

    gui_entry.main([], application_root=root / "current")

    policy = calls[0]["path_policy"]
    assert callable(policy)
    with pytest.raises(ValueError, match="lexicon.data_dir"):
        policy({"lexicon": {"data_dir": str(root / "packages")}})
    policy({"lexicon": {"data_dir": str(tmp_path / "elsewhere")}})

    # A profile inside the managed folder stops the entry before the window.
    calls.clear()
    monkeypatch.setenv("LOCALAPPDATA", str(root))
    with pytest.raises(ValueError, match="overlapping"):
        gui_entry.main([], application_root=root / "current")
    assert calls == []


@pytest.mark.parametrize("config_name", ["default.toml", "custom.toml"])
def test_windowed_source_entry_preserves_explicit_config_and_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config_name: str,
) -> None:
    calls: list[tuple[Path, bool]] = []
    fake_shell = ModuleType("voice_muffin.gui.shell")
    fake_shell.launch = lambda *, config_path, live, **_options: calls.append((config_path, live))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "voice_muffin.gui.shell", fake_shell)
    monkeypatch.delattr(sys, "frozen", raising=False)
    # A failure here must fail the test, never open a startup dialog on the desktop.
    monkeypatch.setattr(portable_entry, "show_startup_error", lambda path: pytest.fail(path.read_text()))
    source_config = tmp_path / "config" / config_name

    assert portable_entry.main(["--config", str(source_config), "--dry-run"]) == 0
    assert calls == [(source_config, False)]


def test_packaged_config_exposes_only_whisper_base_as_installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "config" / "default.toml"
    config.parent.mkdir()
    config.write_text(
        '[models]\n'
        'quality_model = "whisper-base"\n'
        'vosk_small_path = "models/vosk/vosk-model-small-en-us-0.15"\n'
        'vosk_big_path = "models/vosk/vosk-model-en-us-0.22"\n'
        'whisper_base_path = "models/whisper/base.en"\n'
        'whisper_small_path = "models/whisper/small.en"\n'
        '\n'
        '[whisper]\n'
        'device = "cpu"\n'
        'compute_type = "int8"\n',
        encoding="utf-8",
    )
    whisper = tmp_path / "models" / "whisper" / "base.en"
    whisper.mkdir(parents=True)
    for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
        (whisper / name).write_bytes(b"test")
    monkeypatch.chdir(tmp_path)

    verified = portable_entry._verify_config(tmp_path)

    assert verified["quality_model_id"] == "whisper-base"
    assert verified["availability"] == {
        "vosk-big": {"available": False, "missing": ["model directory"]},
        "whisper-base": {"available": True, "missing": []},
        "whisper-small": {"available": False, "missing": ["model directory"]},
    }


def test_startup_error_is_exact_utf8_under_local_app_data(tmp_path: Path) -> None:
    traceback_text = "Traceback (most recent call last):\nValueError: café\n"

    path = portable_entry.write_startup_error(
        traceback_text,
        {"LOCALAPPDATA": str(tmp_path)},
    )

    assert path == tmp_path / "Voice Muffin" / "last-startup-error.txt"
    assert path.read_bytes() == traceback_text.encode("utf-8")


def test_startup_error_path_has_a_bounded_fallback(tmp_path: Path) -> None:
    expected = tmp_path / ".voice-muffin" / "Voice Muffin"
    assert portable_entry.startup_error_path({}, home=tmp_path) == (
        expected / "last-startup-error.txt"
    )
    # One path rule: the error report lands in the same folder as the profile.
    assert data_root_for({}, home=tmp_path) == expected
    local = tmp_path / "Local Ünïcode"
    assert portable_entry.startup_error_path({"LOCALAPPDATA": str(local)}) == (
        data_root_for({"LOCALAPPDATA": str(local)}) / "last-startup-error.txt"
    )
    assert not expected.exists()
    assert not local.exists()


def test_gui_exception_is_logged_and_shown(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}
    error_path = tmp_path / "last-startup-error.txt"

    def fail(_root: Path, _argv: list[str]) -> None:
        raise RuntimeError("early GUI failure")

    def write_error(value: str) -> Path:
        captured["traceback"] = value
        return error_path

    monkeypatch.setattr(portable_entry, "_run_gui", fail)
    monkeypatch.setattr(portable_entry, "write_startup_error", write_error)
    monkeypatch.setattr(
        portable_entry,
        "show_startup_error",
        lambda path: captured.setdefault("shown", path),
    )

    assert portable_entry.main([]) == 1
    assert "RuntimeError: early GUI failure" in str(captured["traceback"])
    assert captured["shown"] == error_path


def test_frozen_preparation_failure_is_logged(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, str] = {}
    monkeypatch.setattr(portable_entry, "bundle_root", lambda: tmp_path)
    monkeypatch.setattr(
        portable_entry,
        "_prepare_frozen_runtime",
        lambda _root: (_ for _ in ()).throw(OSError("bundle CWD unavailable")),
    )
    monkeypatch.setattr(
        portable_entry,
        "write_startup_error",
        lambda value: captured.setdefault("traceback", value) and tmp_path / "error.txt",
    )
    monkeypatch.setattr(portable_entry, "show_startup_error", lambda _path: None)

    assert portable_entry.main([]) == 1
    assert "OSError: bundle CWD unavailable" in captured["traceback"]


def test_verify_bundle_writes_a_success_report(monkeypatch, tmp_path: Path) -> None:
    for name in (
        "_verify_velopack",
        "_verify_frozen_runtime",
        "_verify_bundle_layout",
        "_verify_decoder",
        "_verify_config",
        "_verify_gui_dependencies",
        "_verify_portaudio",
        "_verify_comtypes",
        "_verify_native_hooks",
        "_verify_phonetics",
        "_verify_models_and_packs",
    ):
        monkeypatch.setattr(portable_entry, name, lambda *_args: {"checked": True})
    report_path = tmp_path / "reports" / "verification.json"

    assert portable_entry.verify_bundle(tmp_path, report_path) == 0

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "voice-muffin.portable-verification.v1"
    assert report["success"] is True
    assert "phonetics" in {check["name"] for check in report["checks"]}
    assert {check["status"] for check in report["checks"]} == {"passed"}


def test_verify_bundle_retains_a_failed_check_traceback(monkeypatch, tmp_path: Path) -> None:
    for name in (
        "_verify_velopack",
        "_verify_frozen_runtime",
        "_verify_bundle_layout",
        "_verify_decoder",
        "_verify_config",
        "_verify_gui_dependencies",
        "_verify_portaudio",
        "_verify_comtypes",
        "_verify_native_hooks",
        "_verify_phonetics",
        "_verify_models_and_packs",
    ):
        monkeypatch.setattr(portable_entry, name, lambda *_args: "ok")

    def fail() -> str:
        raise OSError("PortAudio unavailable")

    monkeypatch.setattr(portable_entry, "_verify_portaudio", fail)
    report_path = tmp_path / "verification.json"

    assert portable_entry.verify_bundle(tmp_path, report_path) == 1

    report = json.loads(report_path.read_text(encoding="utf-8"))
    failed = next(check for check in report["checks"] if check["name"] == "portaudio")
    assert report["success"] is False
    assert failed["error_type"] == "OSError"
    assert failed["error"] == "PortAudio unavailable"
    assert "OSError: PortAudio unavailable" in failed["traceback"]


def test_malformed_verifier_mode_does_not_launch_gui(monkeypatch) -> None:
    monkeypatch.setattr(
        portable_entry,
        "_run_gui",
        lambda *_args: (_ for _ in ()).throw(AssertionError("GUI launched")),
    )

    assert portable_entry.main(["--verify-bundle"]) == 2


@pytest.mark.parametrize("argv", [["--multiprocessing-fork", "pipe_handle=1"], ["-B", "-S", "-I", "-c", "helper"]])
def test_frozen_helpers_skip_sdk_and_gui(monkeypatch, tmp_path, argv):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(portable_entry, "bundle_root", lambda: tmp_path)
    calls = []
    monkeypatch.setattr(portable_entry, "_prepare_frozen_runtime", lambda root: calls.append(root))
    monkeypatch.setattr(portable_entry, "_sdk_startup", lambda *_a, **_k: pytest.fail("SDK started"))
    monkeypatch.setattr(portable_entry, "_run_gui", lambda *_: pytest.fail("GUI started"))
    monkeypatch.setenv("VELOPACK_FIRSTRUN", "1")
    monkeypatch.setenv("VELOPACK_RESTART", "1")
    assert portable_entry.main(argv) == 0
    assert calls == [tmp_path]
    assert not portable_entry._helper_arguments(["--config", "-c"])


def test_fast_hook_return_does_not_enter_gui(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    calls = []
    monkeypatch.setattr(portable_entry, "bundle_root", lambda: tmp_path)
    monkeypatch.setattr(portable_entry, "_sdk_startup", lambda args, *, fast: calls.append((args, fast)))
    monkeypatch.setattr(portable_entry, "_prepare_frozen_runtime", lambda *_: pytest.fail("normal startup"))
    assert portable_entry.main(["--veloapp-uninstall", "1.2.3"]) == 0
    assert calls == [(["--veloapp-uninstall", "1.2.3"], True)]
    assert portable_entry.main(["--veloapp-uninstall"]) == 2
    assert portable_entry.main(["--veloapp-uninstall", "01.2.3"]) == 2
    assert len(calls) == 1


def test_verification_resolves_relative_report_before_chdir(monkeypatch, tmp_path):
    import os

    root = tmp_path / "app"
    root.mkdir()
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(portable_entry, "bundle_root", lambda: root)
    monkeypatch.setattr(portable_entry, "_prepare_frozen_runtime", lambda path: os.chdir(path))
    calls = []
    monkeypatch.setattr(portable_entry, "verify_bundle", lambda app, report: calls.append((app, report)) or 0)
    assert portable_entry.main(["--verify-bundle", "report.json"]) == 0
    assert calls == [(root, caller / "report.json")]
    assert portable_entry.main(["--verify-bundle", str(root / "bad.json")]) == 2
    assert len(calls) == 1


@pytest.mark.parametrize("fails", [False, True])
def test_verifier_never_opens_actual_personal_stores_and_closes_environment(tmp_path, monkeypatch, fails):
    from types import SimpleNamespace

    from voice_muffin.core.user_data import data_root_path
    from voice_muffin.runtime import bootstrap

    real = data_root_path()
    stores = ("lexicon/vocabulary.json", "commands/commands.json",
              "applications/application-settings.json", "transcription/punctuation.json")
    for name in stores:
        target = real / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"malformed actual personal file")
    original_open = Path.open
    observed = []

    def record(path, *args, **kwargs):
        observed.append(path)
        if path.is_relative_to(real):
            pytest.fail(f"verifier read a real personal store: {path}")
        return original_open(path, *args, **kwargs)

    environment = SimpleNamespace(quality_model=None if fails else object(),
                                  quality_unavailable_detail=None, specs=(object(),),
                                  model=object(), pack_diagnostics=())
    closed = []

    def load(options):
        folders = (options.command_data_dir, options.lexicon_data_dir,
                   options.applications_data_dir, options.punctuation_data_dir)
        assert all(p is not None and not p.is_relative_to(real) for p in folders)
        assert len({p.parent for p in folders}) == 1
        # The isolation lifetime spans environment loading and shutdown.
        environment.profile = folders[0].parent
        return environment

    def close(value):
        assert value.profile.exists()
        closed.append(value)
        return True

    with monkeypatch.context() as context:
        context.setattr(Path, "open", record)
        context.setattr(bootstrap, "load_runtime_environment", load)
        context.setattr(bootstrap, "close_runtime_environment", close)
        # The fake environment loads no CTranslate2; the OpenMP probe has its own test.
        context.setattr(portable_entry, "_bundled_openmp", lambda root: root / "vcomp140.dll")
        if fails:
            with pytest.raises(RuntimeError, match="quality model"):
                portable_entry._verify_models_and_packs(tmp_path)
        else:
            assert portable_entry._verify_models_and_packs(tmp_path)["command_specs"] == 1
    assert closed == [environment]
    assert not environment.profile.exists()
    assert all((real / name).read_bytes() == b"malformed actual personal file" for name in stores)


def test_secondary_exits_before_manager_and_sdk(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from voice_muffin.platform.windows import install_layout

    root = tmp_path / "install"
    layout = install_layout.InstallLayout("installed", root, root / "current")
    calls = []
    monkeypatch.setattr(install_layout, "inspect_layout", lambda _: layout)
    monkeypatch.setattr(install_layout, "InstanceElection", lambda _: SimpleNamespace(
        primary=False, close=lambda: calls.append("close")
    ))
    monkeypatch.setattr(portable_entry.importlib, "import_module", lambda _: pytest.fail("SDK imported"))
    monkeypatch.setattr(portable_entry, "_run_gui", lambda *_: pytest.fail("GUI started"))
    portable_entry._ordinary_frozen(layout.current, [])
    assert calls == ["close"]


def test_verifier_requires_the_bundled_openmp_runtime(tmp_path: Path, monkeypatch) -> None:
    bundled = tmp_path / "_internal/ctranslate2/vcomp140.dll"
    for loaded in (None, Path("C:/Windows/System32/vcomp140.dll")):
        monkeypatch.setattr(portable_entry, "_loaded_module_path", lambda _name, value=loaded: value)
        with pytest.raises(RuntimeError, match="not the bundled"):
            portable_entry._bundled_openmp(tmp_path)
    monkeypatch.setattr(portable_entry, "_loaded_module_path", lambda _name: bundled.resolve())
    assert portable_entry._bundled_openmp(tmp_path) == bundled.resolve()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows module table")
def test_loaded_module_path_reports_the_file_of_a_loaded_module() -> None:
    assert portable_entry._loaded_module_path("kernel32.dll").name.casefold() == "kernel32.dll"
    assert portable_entry._loaded_module_path("voice-muffin-not-loaded.dll") is None
