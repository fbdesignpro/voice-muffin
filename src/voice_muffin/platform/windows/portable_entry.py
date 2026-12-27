# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import importlib
import json
import multiprocessing
import os
import platform
import re
import sys
import tempfile
import traceback
import zipfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from voice_muffin.release_identity import is_pack_version

_ERROR_FILE_NAME = "last-startup-error.txt"
_VERIFICATION_SCHEMA = "voice-muffin.portable-verification.v1"
_PACKAGED_CONFIG = Path("config/default.toml")


def bundle_root() -> Path:
    """Return the data root beside the frozen executable, or the source checkout root."""

    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[4]


def startup_error_path(
    environ: Mapping[str, str] | None = None,
    *,
    home: Path | None = None,
) -> Path:
    from voice_muffin.core.user_data import data_root_for

    # The same rule as every other personal file, so the report lands beside
    # them even when a stripped-down account has no LOCALAPPDATA.
    return data_root_for(environ, home=home) / _ERROR_FILE_NAME


def write_startup_error(
    traceback_text: str,
    environ: Mapping[str, str] | None = None,
    *,
    home: Path | None = None,
) -> Path:
    """Persist the exact startup traceback before any GUI logging is available."""

    from voice_muffin.core.data_lock import ensure_shared

    path = startup_error_path(environ, home=home)

    ensure_shared(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write bytes so Windows newline translation cannot alter traceback evidence.
    path.write_bytes(traceback_text.encode("utf-8"))
    return path


def show_startup_error(path: Path) -> None:
    """Show the only startup failure surface available to the windowed executable."""

    message = (
        "Voice Muffin could not start.\n\n"
        "The complete error report was written to:\n"
        f"{path}"
    )
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return
    user32 = win_dll("user32", use_last_error=True)
    user32.MessageBoxW(None, message, "Voice Muffin startup error", 0x10)


def _record_check(
    checks: list[dict[str, Any]],
    name: str,
    callback: Callable[[], str | Mapping[str, Any]],
) -> None:
    try:
        detail = callback()
    except Exception as exc:  # noqa: BLE001 -- each boundary must reach the JSON report.
        checks.append(
            {
                "name": name,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
    else:
        checks.append({"name": name, "status": "passed", "detail": detail})


def _verify_frozen_runtime(root: Path) -> Mapping[str, Any]:
    if not getattr(sys, "frozen", False):
        raise RuntimeError("bundle verification must run from the frozen executable")
    executable = Path(sys.executable).resolve()
    if executable.parent != root:
        raise RuntimeError("the executable is not located directly in the bundle root")
    return {
        "executable": str(executable),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


def _verify_project_license(root: Path) -> None:
    # Both the redistributable program and its corresponding source need the license.
    license_text = (root / "LICENSE").read_bytes()
    with zipfile.ZipFile(root / "sources/voice-muffin.zip") as source:
        if "LICENSE" not in source.namelist():
            raise ValueError("corresponding-source archive is missing the project LICENSE")
        if not license_text or source.read("LICENSE") != license_text:
            raise ValueError("project license differs between bundle and corresponding source")


def _verify_third_party_sources(root: Path) -> None:
    from voice_muffin.release_integrity import (
        hash_file,
        reviewed_native_filename,
        source_archive_filename,
    )

    archive_root = root / "sources/third-party"
    catalog = (archive_root / "manifest.json").read_bytes()
    with zipfile.ZipFile(root / "sources/voice-muffin.zip") as source:
        if source.read("packaging/windows/third-party-sources.json") != catalog:
            raise ValueError("third-party source manifest differs from the source bundle")
    manifest = json.loads(catalog)
    records = manifest["archives"]
    for record in records:
        name = record["filename"]
        if not source_archive_filename(name):
            raise ValueError(f"invalid third-party source name: {name}")
        if hash_file(archive_root / name) != record["sha256"]:
            raise ValueError(f"third-party source checksum mismatch: {name}")
    # The CPU-only CTranslate2 binaries are pinned by the locally built wheel's members.
    pinned = {**manifest["native_binary_hashes"],
              **manifest["ctranslate2_cpu_wheel"]["native_binary_hashes"]}
    for name, sha in pinned.items():
        if not reviewed_native_filename(name):
            raise ValueError(f"invalid native runtime name: {name}")
        if hash_file(root / "_internal" / name) != sha:
            raise ValueError(f"reviewed native binary checksum mismatch: {name}")


def _verify_bundle_layout(root: Path) -> Mapping[str, Any]:
    from voice_muffin.gui.assets import REFERENCE_SHEET_ASSETS
    from voice_muffin.gui.fonts import GUI_FONT_ASSETS

    required = (
        Path("VoiceMuffin.exe"),
        Path("_internal"),
        _PACKAGED_CONFIG,
        Path("config/show-badge.png"),
        Path("fonts/ProggyTiny.ttf"),
        Path("fonts/ProggyTiny-LICENSE.txt"),
        Path("fonts/NotoSansVM-Regular.ttf"),
        Path("fonts/NotoSans-LICENSE.txt"),
        Path("fonts/NotoSans-SOURCE.txt"),
        *GUI_FONT_ASSETS,
        *REFERENCE_SHEET_ASSETS,
        Path("config/commands/core.grid_show.yaml"),
        Path("config/commands"),
        Path("config/directives"),
        Path("config/insertion"),
        Path("config/recognition"),
        Path("config/transcription"),
        Path("models/vosk/vosk-model-small-en-us-0.15"),
        Path("models/whisper/base.en"),
        Path("BUILD-INFO.json"),
        Path("VoiceMuffin.ico"),
        Path("LICENSE"),
        Path("THIRD-PARTY-NOTICES/velopack/LICENSE"),
        Path("THIRD-PARTY-NOTICES/ctranslate2/LICENSE"),
        Path("THIRD-PARTY-NOTICES/ctranslate2/NOTICE.txt"),
        Path("THIRD-PARTY-NOTICES/oneDNN/LICENSE"),
        Path("THIRD-PARTY-NOTICES/vosk-model-small-en-us-0.15/LICENSE"),
        Path("THIRD-PARTY-NOTICES/faster-whisper-base.en/LICENSE"),
        Path("THIRD-PARTY-NOTICES/tokenizers/LICENSE"),
        Path("THIRD-PARTY-NOTICES/vosk/LICENSE"),
        Path("THIRD-PARTY-NOTICES/CPython-3.12.9/LICENSE.txt"),
        Path("THIRD-PARTY-NOTICES/Tcl-Tk/license.terms"),
        Path("THIRD-PARTY-NOTICES/Microsoft-VC-runtime/provenance.json"),
        Path("THIRD-PARTY-NOTICES/Microsoft-VC-runtime/NOTICE.txt"),
        Path("THIRD-PARTY-NOTICES/portaudio/LICENSE"),
        Path("THIRD-PARTY-NOTICES/MinGW-runtime/NOTICE.txt"),
        Path("THIRD-PARTY-NOTICES/FrequencyWords/LICENSE.txt"),
        Path("sources/third-party/manifest.json"),
        Path("sources/voice-muffin.zip"),
        Path("README-PORTABLE.md"),
    )
    missing = [path.as_posix() for path in required if not (root / path).exists()]
    if missing:
        raise FileNotFoundError(f"bundle is missing required paths: {missing}")

    forbidden = (
        Path("config/whisper.toml"),
        Path("config/whisper-small.toml"),
        Path("config/benchmark-recording.toml"),
        Path("config/show-badge.png~"),
        Path("models/vosk/vosk-model-en-us-0.22"),
        Path("models/whisper/small.en"),
        Path("models/vosk/vosk-model-small-en-us-0.15/.cache"),
        Path("models/whisper/base.en/.cache"),
        Path("_internal/ctranslate2/libiomp5md.dll"),
        Path("_internal/ctranslate2.dll"),
        Path("THIRD-PARTY-NOTICES/Intel-OpenMP"),
    )
    present = [path.as_posix() for path in forbidden if (root / path).exists()]
    if present:
        raise RuntimeError(f"bundle contains excluded paths: {present}")

    _verify_project_license(root)
    _verify_third_party_sources(root)
    from voice_muffin.release_integrity import verify_build_manifest

    build_info = verify_build_manifest(root)
    return {"required_paths": len(required), "pack_version": build_info.get("pack_version")}


def _verify_decoder(root: Path) -> Mapping[str, Any]:
    from voice_muffin.release_integrity import verify_decoder
    return verify_decoder(root)


def _verify_config(root: Path) -> Mapping[str, Any]:
    from voice_muffin.core.config import load_settings
    from voice_muffin.core.model_paths import ModelSearchRoots
    from voice_muffin.core.user_data import temporary_data_root

    # L6: the bundle alone. No settings overlay, and models only from the
    # bundle, so a personal copy can neither satisfy nor fail a check. The
    # temporary profile also keeps the stores' shared data lock off the real one.
    with temporary_data_root("vm-config-check-") as profile:
        settings = load_settings(root / _PACKAGED_CONFIG, overlay_path=None,
                             punctuation_data_dir=profile / "transcription",
                             command_data_dir=profile / "commands")
    config = settings.config
    expected = {
        "acceleration": {"enabled": False, "accepted_offer": None},
        "quality_model_id": "whisper-base",
        "quality_provider": "whisper",
        "quality_model": "models/whisper/base.en",
        "immediate_model": "models/vosk/vosk-model-small-en-us-0.15",
        "device": "cpu",
        "compute_type": "int8",
        "availability": {
            "vosk-big": {"available": False, "missing": ["model directory"]},
            "whisper-base": {"available": True, "missing": []},
            "whisper-small": {
                "available": False,
                "missing": ["model directory"],
            },
        },
    }
    actual = {
        "acceleration": {"enabled": settings.acceleration.enabled,
                         "accepted_offer": settings.acceleration.accepted_offer},
        "quality_model_id": config.models.quality_model,
        "quality_provider": config.models.selected_definition.provider_id,
        "quality_model": config.models.selected_path,
        "immediate_model": config.models.vosk_small_path,
        "device": config.whisper.device,
        "compute_type": config.whisper.compute_type,
        "availability": {
            record.model_id: {
                "available": record.available,
                "missing": list(record.missing_components),
            }
            for record in config.models.availability(ModelSearchRoots(application=root))
        },
    }
    if actual != expected:
        raise ValueError(f"packaged recognition settings differ: expected={expected}, actual={actual}")
    return actual


def _verify_gui_dependencies() -> Mapping[str, Any]:
    from voice_muffin.gui.fonts import register_and_verify_gui_fonts

    modules = (
        "customtkinter",
        "PIL.Image",
        "pystray",
        "numpy",
        "faster_whisper",
        # The settings.toml writer behind the GUI's model choice (M138).
        "tomlkit",
    )
    for module_name in modules:
        importlib.import_module(module_name)
    tkinter = importlib.import_module("tkinter")
    interpreter = tkinter.Tcl()
    return {
        "imports": list(modules),
        "tcl_patchlevel": interpreter.eval("info patchlevel"),
        "font_faces": register_and_verify_gui_fonts(),
    }


def _verify_portaudio() -> Mapping[str, Any]:
    sounddevice = importlib.import_module("sounddevice")
    version = sounddevice.get_portaudio_version()
    # Device identities require this export from the same bundled DLL as capture.
    dll = ctypes.CDLL(sounddevice._libname)
    _mapping_export = dll.PaWasapi_GetIMMDevice
    return {"portaudio_version": str(version), "wasapi_endpoint_mapping": True}


def _verify_comtypes() -> Mapping[str, Any]:
    from voice_muffin.platform.windows.uia import ComtypesLoader

    result = ComtypesLoader().preload()
    if not result.available:
        raise RuntimeError(result.diagnostic or "UI Automation definitions are unavailable")
    return {
        "available": result.available,
        "imported_on_main_thread": result.imported_on_main_thread,
        "external_import": result.external_import,
    }


def _verify_native_hooks() -> Mapping[str, Any]:
    native = importlib.import_module("voice_muffin.platform.windows._hooks_native")
    handle = native.create_pump(1)
    native.stop(handle)
    state = native.wait_ready(handle, 1000)
    if state != native.READY_STOPPED:
        raise RuntimeError(f"native hook pump stopped in unexpected state {state!r}")
    return {"state": "READY_STOPPED"}


def _verify_models_and_packs(root: Path) -> Mapping[str, Any]:
    from voice_muffin.core.model_paths import ModelSearchRoots
    from voice_muffin.core.user_data import temporary_data_root
    from voice_muffin.runtime.bootstrap import (
        EnvironmentOptions,
        close_runtime_environment,
        load_runtime_environment,
    )

    # All four personal stores and the data lock are isolated from the very
    # first config load; no overlay and bundle-only model roots keep the check
    # to the bundle (L6).
    with temporary_data_root("voice-muffin-self-check-") as data:
        environment = load_runtime_environment(EnvironmentOptions(
            config_path=root / _PACKAGED_CONFIG,
            command_data_dir=data / "commands",
            lexicon_data_dir=data / "lexicon",
            applications_data_dir=data / "applications",
            punctuation_data_dir=data / "transcription",
            settings_path=None,
            model_roots=ModelSearchRoots(application=root),
        ))
        try:
            if environment.quality_model is None:
                raise RuntimeError("the Whisper quality model did not load")
            if environment.quality_unavailable_detail is not None:
                raise RuntimeError(environment.quality_unavailable_detail)
            return {
                "command_specs": len(environment.specs),
                "immediate_model": type(environment.model).__name__,
                "quality_model": type(environment.quality_model).__name__,
                "pack_diagnostics": len(environment.pack_diagnostics),
                "openmp_runtime": str(_bundled_openmp(root)),
            }
        finally:
            if close_runtime_environment(environment) is False:
                raise RuntimeError("isolated verification environment did not fully close")


def _loaded_module_path(name: str) -> Path | None:
    """Return the file a loaded Windows module came from, or None when it is not loaded."""
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return None
    kernel32 = win_dll("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.GetModuleHandleW.argtypes = (ctypes.c_wchar_p,)
    kernel32.GetModuleFileNameW.restype = ctypes.c_uint32
    kernel32.GetModuleFileNameW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32)
    handle = kernel32.GetModuleHandleW(name)
    if not handle:
        return None
    buffer = ctypes.create_unicode_buffer(32768)
    length = kernel32.GetModuleFileNameW(handle, buffer, len(buffer))
    return Path(buffer.value[:length]).resolve() if length else None


def _bundled_openmp(root: Path) -> Path:
    # Builders and many PCs have a System32 vcomp140.dll; prove the loaded Whisper
    # runtime uses the bundled copy, which a clean Windows install depends on.
    from voice_muffin.release_integrity import MSVC_DLLS

    expected = (root / "_internal" / MSVC_DLLS["vcomp140.dll"]).resolve()
    loaded = _loaded_module_path("vcomp140.dll")
    if loaded != expected:
        raise RuntimeError(f"CTranslate2 loaded OpenMP from {loaded}, not the bundled {expected}")
    return loaded


def _verify_phonetics(root: Path) -> Mapping[str, Any]:
    from rapidfuzz.distance import Levenshtein

    from voice_muffin.devtools.prepare_phonetics import verify_stage
    from voice_muffin.phonetics.config import PhoneticsConfig
    from voice_muffin.phonetics.pronunciation import PronunciationService
    from voice_muffin.release_integrity import MSVC_DLLS

    native = root / "phonetics/espeak-ng"
    for location in MSVC_DLLS.values():
        if not (root / "_internal" / location).is_file():
            raise RuntimeError(f"bundled MSVC runtime is missing: {location}")
    verify_stage(native)
    service = PronunciationService(PhoneticsConfig(
        library_path=str(native / "libespeak-ng.dll"),
        data_path=str(native / "espeak-ng-data"),
    ))
    right, write = service.pronounce(("right", "write"))
    score = Levenshtein.normalized_similarity(right, write)
    if not right or not write or score != 1:
        raise RuntimeError("bundled pronunciation/similarity smoke test failed")
    parallel = {}
    for jobs in (2, 4):
        worker_service = PronunciationService(PhoneticsConfig(
            library_path=str(native / "libespeak-ng.dll"),
            data_path=str(native / "espeak-ng-data"), jobs=jobs,
        ))
        worker_phones = worker_service.pronounce(("right", "write", "rite", "right"))
        if any(phones != right for phones in worker_phones):
            raise RuntimeError(f"bundled {jobs}-worker pronunciations differ")
        parallel[str(jobs)] = "passed"
    return {"backend": service.provider.identity, "right": right, "write": write,
            "score": score, "parallel_jobs": parallel}


VERIFICATION_CHECKS = {
    "frozen_runtime", "decoder_layout", "bundle_layout", "packaged_config", "comtypes_uia",
    "gui_dependencies", "portaudio", "native_hooks", "phonetics",
    "models_and_command_packs", "velopack",
}


def _verify_velopack() -> Mapping[str, Any]:
    sdk = importlib.import_module("velopack")
    for name in ("App", "UpdateManager", "VelopackLocatorConfig", "GithubSource"):
        if not callable(getattr(sdk, name, None)):
            raise TypeError(f"Velopack API missing {name}")
    return {"sdk": "velopack"}


def verify_bundle(root: Path, report_path: Path) -> int:
    """Exercise all frozen-only dependencies without opening a GUI or microphone."""

    checks: list[dict[str, Any]] = []
    for name, callback in (
        ("velopack", _verify_velopack),
        ("frozen_runtime", lambda: _verify_frozen_runtime(root)),
        ("bundle_layout", lambda: _verify_bundle_layout(root)),
        ("decoder_layout", lambda: _verify_decoder(root)),
        ("packaged_config", lambda: _verify_config(root)),
        # UIA owns the main-thread COM apartment; validate it before GUI/tray
        # dependencies have any opportunity to initialize Windows facilities.
        ("comtypes_uia", _verify_comtypes),
        ("gui_dependencies", _verify_gui_dependencies),
        ("portaudio", _verify_portaudio),
        ("native_hooks", _verify_native_hooks),
        ("phonetics", lambda: _verify_phonetics(root)),
        ("models_and_command_packs", lambda: _verify_models_and_packs(root)),
    ):
        _record_check(checks, name, callback)

    success = all(check["status"] == "passed" for check in checks)
    report = {
        "schema": _VERIFICATION_SCHEMA,
        "success": success,
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "bundle_root": str(root),
        "checks": checks,
    }
    report_path = report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0 if success else 1


def _run_gui(root: Path, argv: Sequence[str]) -> None:
    from voice_muffin.gui.__main__ import main as gui_main

    gui_main(argv, default_config_path=root / _PACKAGED_CONFIG, application_root=root)


def _prepare_frozen_runtime(root: Path) -> None:
    """Anchor relative bundle paths before either verifier or GUI imports."""

    if not getattr(sys, "frozen", False):
        return
    # Every shipped path is intentionally relative to the folder beside the
    # executable, so launching from Explorer or another CWD behaves identically.
    os.chdir(root)
    multiprocessing.freeze_support()


_FAST_HOOKS = {
    "--veloapp-install", "--veloapp-updated", "--veloapp-obsolete", "--veloapp-uninstall",
}


def _helper_arguments(argv: Sequence[str]) -> bool:
    if argv and argv[0] == "--multiprocessing-fork":
        return True
    # Only interpreter options at the beginning count; an ordinary GUI argument
    # containing "-c" must not bypass normal startup.
    index = 0
    while index < len(argv):
        item = argv[index]
        if re.fullmatch(r"-[BESIsOPqvub]+", item) or item.startswith(("-X", "-W")) and len(item) > 2:
            index += 1
        elif item in ("-X", "-W", "--check-hash-based-pycs") and index + 1 < len(argv):
            index += 2
        else:
            break
    return index < len(argv) and argv[index] == "-c"


def _sdk_startup(argv: Sequence[str], *, fast: bool = False) -> None:
    from voice_muffin.platform.windows import install_layout

    sdk = importlib.import_module("velopack")
    if fast:
        os.environ.pop("VELOPACK_DEBUG", None)
    def event(name: str) -> Callable[..., None]:
        return lambda *args: install_layout.startup_events.append((name, args))

    (sdk.App()
        .set_args(list(argv))
        .on_after_install_fast_callback(event("install"))
        .on_after_update_fast_callback(event("updated"))
        .on_before_update_fast_callback(event("obsolete"))
        .on_before_uninstall_fast_callback(event("uninstall"))
        .on_first_run(event("first_run"))
        .on_restarted(event("restarted"))
        .run())


def _ordinary_frozen(root: Path, argv: Sequence[str]) -> None:
    from voice_muffin.platform.windows import install_layout

    layout = install_layout.inspect_layout(Path(sys.executable))
    election = None
    try:
        if layout.kind == "installed":
            election = install_layout.InstanceElection(layout.root)
            if not election.primary:
                return
        if layout.kind != "onedir":
            sdk = importlib.import_module("velopack")
            try:
                manager = sdk.UpdateManager(str(layout.root))
            except RuntimeError:
                layout = install_layout.InstallLayout("onedir", root, root)
            else:
                if (manager.get_app_id() != install_layout.PACK_ID
                        or manager.get_is_portable() != (layout.kind == "portable")):
                    raise ValueError("Velopack locator disagrees with local layout")
                _sdk_startup(argv)
        install_layout.active_layout = layout
        install_layout.active_election = election
        _run_gui(root, argv)
    finally:
        install_layout.active_election = None
        install_layout.active_layout = None
        if election is not None:
            election.close()


def main(argv: Sequence[str] | None = None) -> int:
    selected_argv = list(sys.argv[1:] if argv is None else argv)
    frozen = getattr(sys, "frozen", False) and sys.platform == "win32"
    root = bundle_root()
    if frozen and _helper_arguments(selected_argv):
        _prepare_frozen_runtime(root)
        return 0
    if frozen and selected_argv and selected_argv[0].startswith("--veloapp-"):
        try:
            if (len(selected_argv) != 2 or selected_argv[0] not in _FAST_HOOKS
                    or not is_pack_version(selected_argv[1])):
                raise ValueError("malformed Velopack lifecycle hook")
            _sdk_startup(selected_argv, fast=True)
            return 0
        except Exception:  # noqa: BLE001 -- lifecycle failure must never open the GUI.
            if sys.stderr is not None:
                traceback.print_exc()
            else:
                # The windowed bootloader has no stderr. Retain a diagnostic
                # outside personal data and do not block a lifecycle hook with UI.
                try:
                    with tempfile.NamedTemporaryFile(
                        prefix="vm-lifecycle-error-", suffix=".txt", mode="w",
                        encoding="utf-8", delete=False,
                    ) as lifecycle_report:
                        lifecycle_report.write(traceback.format_exc())
                except OSError:
                    pass
            return 2

    if selected_argv and selected_argv[0] == "--verify-bundle":
        if len(selected_argv) != 2:
            return 2
        from voice_muffin.platform.windows.install_layout import validate_report_path

        try:
            report = validate_report_path(Path(selected_argv[1]), root)
        except (ValueError, OSError):
            traceback.print_exc()
            return 2
        _prepare_frozen_runtime(root)
        from voice_muffin.core.user_data import temporary_data_root

        # The stages isolate themselves too; this also covers the other checks.
        with temporary_data_root("vm-verification-profile-"):
            return verify_bundle(root, report)

    try:
        _prepare_frozen_runtime(root)
        if frozen:
            _ordinary_frozen(root, selected_argv)
        else:
            _run_gui(root, selected_argv)
    except Exception:  # noqa: BLE001 -- this is the final windowed-process boundary.
        traceback_text = traceback.format_exc()
        try:
            if frozen:
                from voice_muffin.core.user_data import data_root_path
                from voice_muffin.platform.windows.install_layout import disjoint

                disjoint(data_root_path(), root.parent if root.name.casefold() == "current" else root)
            error_path = write_startup_error(traceback_text)
        except Exception as write_error:  # noqa: BLE001 -- do not write into a rejected root.
            win_dll = getattr(ctypes, "WinDLL", None)
            message = f"Voice Muffin could not start.\n{traceback_text}\nReport could not be saved: {write_error}"
            if win_dll is not None:
                win_dll("user32").MessageBoxW(None, message, "Voice Muffin startup error", 0x10)
            else:
                print(message, file=sys.stderr)
            return 1
        try:
            show_startup_error(error_path)
        except Exception:  # noqa: BLE001, S110 -- the traceback file remains authoritative.
            pass
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
