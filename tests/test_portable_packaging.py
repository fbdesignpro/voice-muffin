# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import sys
import tomllib
import zipfile
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import pytest

from voice_muffin.core import model_catalog
from voice_muffin.devtools import build_release
from voice_muffin.gui.build_info import display_version, packaged_build_date


def _git(repo: Path, *args: str) -> None:
    import subprocess

    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.mark.parametrize("tag,edit,stable", [
    ("v0.1.0", None, True),
    (None, None, False),
    ("v0.1.1", None, False),
    ("v0.1.0", "version", False),
    ("v0.1.0", "untracked", False),
    ("v0.1.0", "staged", False),
])
def test_build_identity_uses_clean_matching_tag(tmp_path: Path, tag, edit, stable) -> None:
    repo = tmp_path
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "release fixture")
    path = repo / build_release._VERSION_FILE
    path.parent.mkdir(parents=True)
    path.write_text('__version__ = "0.1.0"\n')
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "version")
    if tag:
        _git(repo, "tag", tag)
    if edit in {"version", "staged"}:
        path.write_text('__version__ = "0.1.1"\n')
        if edit == "staged":
            _git(repo, "add", ".")
    elif edit == "untracked":
        (repo / "new.txt").write_text("untracked")
    original = path.read_bytes()
    stamp = datetime(2026, 8, 25, 14, 3, 2, tzinfo=UTC)
    identity = build_release.read_build_identity(repo, built_at=stamp)
    assert identity.stable is stable
    assert identity.dirty is bool(edit)
    assert identity.pack_version == (
        identity.version if stable else f"{identity.version}-dev.20260825T140302Z"
    )
    assert path.read_bytes() == original


@pytest.mark.parametrize("text", ['__version__ = "0.2"\n', '__version__ = "0.1.0.dev1"\n', "x = 1\n"])
def test_source_version_rejects_non_stable_literals(text: str) -> None:
    with pytest.raises(ValueError, match="__version__"):
        build_release.read_source_version(text)


def test_pe_version_word_bounds() -> None:
    assert build_release.pe_version("65535.0.65535") == (65535, 0, 65535, 0)
    with pytest.raises(ValueError, match="16-bit"):
        build_release.pe_version("0.65536.0")


def test_safe_remove_only_deletes_a_strict_child(tmp_path: Path) -> None:
    allowed_root = tmp_path / "build" / "portable"
    target = allowed_root / "one-build"
    target.mkdir(parents=True)
    (target / "marker.txt").write_text("keep scope exact", encoding="utf-8")

    build_release.safe_remove(target, allowed_root=allowed_root)

    assert not target.exists()
    with pytest.raises(ValueError, match="refusing to remove"):
        build_release.safe_remove(allowed_root, allowed_root=allowed_root)
    with pytest.raises(ValueError, match="refusing to remove"):
        build_release.safe_remove(tmp_path / "outside", allowed_root=allowed_root)


def _seed_external_inputs(repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for relative_path in build_release._EXTERNAL_FILES:
        path = repo_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        contents = (
            '[models]\nquality_model = "vosk-big"\n'
            '\n[whisper]\ndevice = "cuda"\ncompute_type = "float16"\n'
            if relative_path == Path("config/default.toml")
            else relative_path.as_posix()
        )
        if relative_path.suffix in {".yaml", ".txt"} and relative_path.parts[0] == "config":
            # Config validation now runs from the copied tree, not the checkout.
            path.write_bytes((Path(__file__).resolve().parents[1] / relative_path).read_bytes())
        else:
            path.write_text(contents, encoding="utf-8")
    models = []
    for asset in model_catalog.BUNDLED:
        relative_model = Path(asset.destination)
        data = asset.destination.encode()
        pin = model_catalog.File("model.data", len(data), sha256(data).hexdigest())
        models.append(replace(asset, files=(pin,)))
        model_root = repo_root / relative_model
        model_root.mkdir(parents=True)
        (model_root / "model.data").write_bytes(relative_model.as_posix().encode())
        cache_root = model_root / ".cache"
        cache_root.mkdir()
        (cache_root / "download.json").write_text("not portable", encoding="utf-8")
    monkeypatch.setattr(model_catalog, "BUNDLED", tuple(models))


def test_external_data_copy_uses_the_reviewed_allowlist(tmp_path: Path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    bundle_root = tmp_path / "bundle"
    _seed_external_inputs(repo_root, monkeypatch)
    forbidden = repo_root / "config" / "whisper.toml"
    forbidden.write_text("provider = 'vosk'", encoding="utf-8")

    build_release.copy_external_data(repo_root, bundle_root)
    build_release.assert_bundle_allowlist(bundle_root)

    assert all((bundle_root / path).is_file() for path in build_release._EXTERNAL_FILES)
    assert (bundle_root / "LICENSE").read_bytes() == (repo_root / "LICENSE").read_bytes()
    assert (bundle_root / "fonts/ProggyTiny.ttf").is_file()
    assert (bundle_root / "fonts/ProggyTiny-LICENSE.txt").is_file()
    for relative in ("manual/reference-sheet.html", "manual/assets/muffin.png"):
        assert (bundle_root / relative).read_bytes() == (repo_root / relative).read_bytes()
    assert (bundle_root / "config/commands/core.grid_show.yaml").is_file()
    # AppConfig loads these at startup in the portable distribution too.
    for name in (
        "homophones.en-US.yaml",
        "phone-distances.en-US.yaml",
        "punctuation/brackets.en-US.yaml",
        "punctuation/quotes.en-US.yaml",
        "punctuation/sentence.en-US.yaml",
        "punctuation/spacing.en-US.yaml",
        "punctuation/symbols.en-US.yaml",
        "replacements/abbreviations.en-US.yaml",
        "replacements/programming.en-US.yaml",
        "sound-alikes.en-US.txt",
        "stopwords.en-US.txt",
        "word-frequencies.en-US.txt",
    ):
        relative = Path("config/transcription") / name
        assert (bundle_root / relative).read_bytes() == (repo_root / relative).read_bytes()
    assert (bundle_root / "config" / "default.toml").is_file()
    assert 'quality_model = "vosk-big"' in (
        repo_root / "config" / "default.toml"
    ).read_text(encoding="utf-8")
    assert 'quality_model = "whisper-base"' in (
        bundle_root / "config" / "default.toml"
    ).read_text(encoding="utf-8")
    assert 'device = "cuda"' in (repo_root / "config" / "default.toml").read_text(
        encoding="utf-8"
    )
    packaged_config = (bundle_root / "config" / "default.toml").read_text(encoding="utf-8")
    # Portable bundles must run without requiring the developer's CUDA runtime.
    assert 'device = "cpu"' in packaged_config
    assert 'compute_type = "int8"' in packaged_config
    assert not (bundle_root / "config" / "default.toml").read_bytes().startswith(
        b"\xef\xbb\xbf"
    )
    assert not (bundle_root / "config" / "whisper.toml").exists()
    assert (bundle_root / build_release._VOSK_MODEL / "model.data").is_file()
    assert (bundle_root / build_release._WHISPER_MODEL / "model.data").is_file()
    assert not (bundle_root / build_release._VOSK_MODEL / ".cache").exists()
    assert not (bundle_root / build_release._WHISPER_MODEL / ".cache").exists()
    assert not (bundle_root / "models/vosk/vosk-model-en-us-0.22").exists()
    assert not (bundle_root / "models/whisper/small.en").exists()


def test_corresponding_source_contains_project_license(tmp_path, monkeypatch):
    from voice_muffin.devtools import prepare_phonetics
    from voice_muffin.platform.windows import portable_entry

    repo_root = tmp_path / "snapshot"
    bundle_root = tmp_path / "bundle"
    repo_root.mkdir()
    bundle_root.mkdir()
    (repo_root / "build/phonetics/espeak-ng").mkdir(parents=True)
    (repo_root / "packaging/windows/notices").mkdir(parents=True)
    license_text = (Path(__file__).resolve().parents[1] / "LICENSE").read_bytes()
    (repo_root / "LICENSE").write_bytes(license_text)
    (bundle_root / "LICENSE").write_bytes(license_text)
    excluded = {"src/voice_muffin/devtools/audit_port.py", "tools/testing/model_fixture.py",
                "tools/testing/model_tls_check.py", ".signing/signing.toml", "private/SIGNING.md"}
    included = {"docs/windows-signing.md", "tools/setup_signing.py", "BUILDING.md",
                "RELEASING.md", "manual/start.md", "manual/assets/muffin.png"}
    for name in excluded | included:
        (repo_root / name).parent.mkdir(parents=True, exist_ok=True)
        (repo_root / name).touch()
    monkeypatch.setattr(prepare_phonetics, "verify_stage", lambda _: None)
    monkeypatch.setattr(build_release.importlib.metadata, "distributions", lambda: ())

    build_release.copy_phonetics_data(repo_root, bundle_root)

    with zipfile.ZipFile(bundle_root / "sources/voice-muffin.zip") as archive:
        assert archive.read("LICENSE") == license_text
        assert included.issubset(archive.namelist())
        assert excluded.isdisjoint(archive.namelist())
    portable_entry._verify_project_license(bundle_root)


@pytest.mark.parametrize("name", ["dbghelp.dll", "DBGCORE.DLL", "api-ms-win-crt-heap-l1-1-0.dll",
                                  "ucrtbase.dll", "libportaudio64bit-asio.dll", "cudnn64_9.dll",
                                  "libiomp5md.dll", "mkl_core.2.dll", "cublas64_12.dll",
                                  "cudart64_12.dll", "ucrtbase"])
def test_final_inventory_rejects_excluded_host_libraries(tmp_path, name):
    from voice_muffin.release_integrity import verify_native_inventory

    internal = tmp_path / "_internal"
    internal.mkdir()
    (internal / "libportaudio64bit.dll").touch()
    verify_native_inventory(tmp_path)
    (internal / name).touch()
    with pytest.raises(ValueError, match="excluded Windows payload"):
        verify_native_inventory(tmp_path)


def test_msvc_selection_uses_only_complete_versioned_x64_redist(tmp_path):
    root = tmp_path / "VC/Redist/MSVC"
    complete = root / "14.51.36231/x64/Microsoft.VC145.CRT"
    # 14.99.0 lacks everything; 14.98.0 lacks only the sibling OpenMP runtime.
    without_openmp = root / "14.98.0/x64/Microsoft.VC145.CRT"
    for folder in (complete, without_openmp, root / "14.99.0/x64/Microsoft.VC145.CRT",
                   root / "99.0/x86/Microsoft.VC145.CRT", root / "v145/x64/Microsoft.VC145.CRT"):
        folder.mkdir(parents=True)
        for name in build_release.MSVC_DLLS:
            if folder in (complete, without_openmp) or folder.parent.name != "x64":
                path = build_release.msvc_redist_file(folder, name)
                if folder == without_openmp and name == "vcomp140.dll":
                    continue
                path.parent.mkdir(exist_ok=True)
                path.touch()
    assert build_release.select_msvc_redist_dir(tmp_path) == complete.resolve()
    assert build_release.msvc_redist_file(complete, "vcomp140.dll").parent.name == "Microsoft.VC145.OpenMP"


def test_mic_only_patch_defers_av_import_and_preserves_pcm_helper():
    import builtins

    upstream = '''\nimport av\n\ndef decode_audio():\n    resampler = av.audio.resampler.AudioResampler()\n    return resampler\n\ndef _ignore_invalid_frames(frames):\n    iterator = iter(frames)\n    return iterator\n\ndef _group_frames(frames):\n    fifo = av.audio.fifo.AudioFifo()\n    return fifo\n\ndef pad_or_trim(value):\n    return value\n'''
    imports = []

    def import_module(name, *args, **kwargs):
        imports.append(name)
        if name == "av":
            raise ImportError("optional media decoder absent")
        return builtins.__import__(name, *args, **kwargs)

    namespace = {"__builtins__": {**vars(builtins), "__import__": import_module}}
    exec(build_release.lazy_whisper_media_imports(upstream), namespace)  # noqa: S102 -- fixed fixture
    assert not imports
    assert namespace["pad_or_trim"](42) == 42
    with pytest.raises(RuntimeError, match="Media-file decoding is not included"):
        namespace["decode_audio"]()
    assert imports == ["av"]
    with pytest.raises(ValueError, match="unexpected faster-whisper"):
        build_release.lazy_whisper_media_imports("import av")


@pytest.mark.parametrize("device,compute_type", [
    ("cuda", "float16"), ("cuda", "int8_float16"), ("cpu", "float32"),
])
@pytest.mark.parametrize("validation_fails", [False, True])
def test_packaging_preserves_local_profile_bytes_even_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    device: str, compute_type: str, validation_fails: bool,
) -> None:
    repo_root = tmp_path / "repo"
    bundle_root = tmp_path / "bundle"
    _seed_external_inputs(repo_root, monkeypatch)
    config_path = repo_root / "config/default.toml"
    source = (
        '[models]\r\nquality_model = "whisper-small"\r\n'
        '[whisper]\r\n#device = "cpu"\r\n#compute_type = "int8"\r\n'
        f'device = "{device}" # local device\r\n'
        f'compute_type = "{compute_type}" # local precision\r\n'
        'beam_size = 3\r\n'
    ).encode()
    config_path.write_bytes(source)
    build_release._validate_portable_source_config(repo_root)

    if validation_fails:
        def fail_validation(_bundle_root: Path) -> None:
            raise ValueError("injected packaged validation failure")

        monkeypatch.setattr(build_release, "_validate_packaged_config", fail_validation)
        with pytest.raises(ValueError, match="injected packaged validation failure"):
            build_release.copy_external_data(repo_root, bundle_root)
    else:
        build_release.copy_external_data(repo_root, bundle_root)

    assert config_path.read_bytes() == source
    packaged = tomllib.loads((bundle_root / "config/default.toml").read_text("utf-8"))
    # CPU/int8 and the bundled model are portability requirements, not preferences.
    assert packaged["whisper"]["device"] == "cpu"
    assert packaged["whisper"]["compute_type"] == "int8"
    assert packaged["models"]["quality_model"] == "whisper-base"
    assert packaged["whisper"]["beam_size"] == 3


def test_home_build_date_uses_the_builder_timestamp_beside_the_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_root = tmp_path / "bundle with spaces"
    _seed_external_inputs(bundle_root, monkeypatch)
    for asset in model_catalog.BUNDLED:
        (bundle_root / asset.destination / ".cache/download.json").unlink()
    built_at = datetime(2026, 8, 28, 14, 3, 2, tzinfo=UTC)
    identity = build_release.BuildIdentity("0.1.0", "a" * 40, "a1b2c3d4", True, built_at)
    monkeypatch.setattr(build_release, "_distribution_version", lambda _name: "test-version")
    internal = bundle_root / "_internal"
    (internal / "espeak-native").mkdir(parents=True)
    (internal / "espeak-native/libespeak-ng.dll").write_bytes(b"espeak")
    for name, location in build_release.MSVC_DLLS.items():
        (internal / location).parent.mkdir(parents=True, exist_ok=True)
        (internal / location).write_bytes(name.encode())
    extension = internal / "_hooks_native.cp312-win_amd64.pyd"
    extension.write_bytes(b"native extension")
    native = {"inputs": {}, "sha256": build_release._file_sha256(extension)}
    decoder = bundle_root / "decoder"
    (decoder / "_internal").mkdir(parents=True)
    (decoder / "VoiceMuffinGPU.exe").write_bytes(b"decoder")
    (decoder / "_internal/decoder-version.txt").write_text(identity.pack_version)
    for dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "python312.dll"):
        (decoder / "_internal" / dll).write_bytes(b"private")
    (internal / "voice_muffin").mkdir()
    (internal / "voice_muffin/probe.pcm").write_bytes(
        (Path(__file__).parents[1] / "src/voice_muffin/probe.pcm").read_bytes())
    build_release.write_build_info(bundle_root, identity, native)
    build_release.verify_payload(bundle_root, native)
    payload = bundle_root / build_release._WHISPER_MODEL / "model.data"
    original = payload.read_bytes()
    payload.write_bytes(b"!" + original[1:])
    build_release.write_build_info(bundle_root, identity, native)
    with pytest.raises(ValueError, match="hash_mismatch"):
        build_release.verify_payload(bundle_root, native)
    payload.write_bytes(original)
    build_release.write_build_info(bundle_root, identity, native, small_fixture=True)
    with pytest.raises(ValueError, match="Small source policy"):
        build_release.verify_payload(bundle_root, native)
    build_release.verify_payload(bundle_root, native, small_fixture=True)
    build_release.write_build_info(bundle_root, identity, native)
    (internal / "msvcp140.dll").write_bytes(b"altered by signer")
    with pytest.raises(ValueError, match="DLL differs"):
        build_release.verify_payload(bundle_root, native)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(bundle_root / "VoiceMuffin.exe"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "BUILD-INFO.json").write_text("not the bundle manifest", encoding="utf-8")

    manifest = json.loads((bundle_root / "BUILD-INFO.json").read_text(encoding="utf-8"))
    assert manifest["pack_version"] == "0.1.0-dev.20260828T140302Z"
    assert display_version() == manifest["pack_version"]
    assert manifest["built_at_utc"] == "2026-08-28T14:03:02+00:00"
    assert manifest["default_config"] == "config/default.toml"
    assert manifest["target"]["quality_model_id"] == "whisper-base"
    assert packaged_build_date() == "2026-08-28 14:03:02 UTC"


@pytest.mark.parametrize("frozen", [None, False])
def test_source_launch_never_reads_portable_build_metadata(
    monkeypatch: pytest.MonkeyPatch, frozen: bool | None,
) -> None:
    if frozen is None:
        monkeypatch.delattr(sys, "frozen", raising=False)
    else:
        monkeypatch.setattr(sys, "frozen", frozen, raising=False)

    def unexpected_read(*_args: object, **_kwargs: object) -> str:
        pytest.fail("source launch tried to read packaged build metadata")

    monkeypatch.setattr(Path, "read_text", unexpected_read)
    assert packaged_build_date() is None


@pytest.mark.parametrize("timestamp", [
    "2026-08-28T14:03:02Z",
    "2026-08-28T10:03:02-04:00",
    "2026-08-29T00:03:02+10:00",
])
def test_home_build_date_normalizes_the_recorded_timezone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timestamp: str,
) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "VoiceMuffin.exe"))
    (tmp_path / "BUILD-INFO.json").write_text(json.dumps({
        "schema": "voice-muffin.release-build.v1", "built_at_utc": timestamp,
    }), encoding="utf-8")

    assert packaged_build_date() == "2026-08-28 14:03:02 UTC"


@pytest.mark.parametrize("payload", [
    None, b"invalid json", b"\xff", b"null", b"[]", b"{}",
    b'{"schema": "unsupported", "built_at_utc": "2026-08-28T14:03:02Z"}',
    b'{"schema": "voice-muffin.release-build.v1"}',
    b'{"schema": "voice-muffin.release-build.v1", "built_at_utc": null}',
    b'{"schema": "voice-muffin.release-build.v1", "built_at_utc": 123}',
    b'{"schema": "voice-muffin.release-build.v1", "built_at_utc": "not-a-date"}',
    b'{"schema": "voice-muffin.release-build.v1", "built_at_utc": "2026-08-28T14:03:02"}',
])
def test_missing_or_invalid_build_metadata_leaves_the_footer_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes | None,
) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "VoiceMuffin.exe"))
    if payload is not None:
        (tmp_path / "BUILD-INFO.json").write_bytes(payload)

    assert packaged_build_date() is None


def test_unreadable_build_metadata_does_not_block_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    def denied(*_args: object, **_kwargs: object) -> str:
        raise PermissionError("unreadable build metadata")

    monkeypatch.setattr(Path, "read_text", denied)
    assert packaged_build_date() is None


def test_model_tree_hash_is_stable_and_path_sensitive(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    for root, order in ((first, ("a", "b")), (second, ("b", "a"))):
        root.mkdir()
        for name in order:
            (root / f"{name}.bin").write_bytes(name.encode("ascii"))

    assert build_release.hash_tree(first) == build_release.hash_tree(second)

    (second / "b.bin").rename(second / "c.bin")
    assert build_release.hash_tree(first)["sha256"] != build_release.hash_tree(second)[
        "sha256"
    ]


def test_tracked_spec_keeps_the_portable_executable_windowed() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    spec = (repo_root / "packaging/windows/VoiceMuffin.spec").read_text(encoding="utf-8")

    assert 'name="VoiceMuffin"' in spec
    assert "console=False" in spec
    assert "upx=False" in spec
    assert 'contents_directory="_internal"' in spec
    assert 'hookspath=[str(repo_root / "packaging/windows/hooks")]' in spec
    assert '(str(tcl_root / "tcl8.6"), "_tcl_data")' in spec
    assert '(str(tcl_root / "tk8.6"), "_tk_data")' in spec
    assert "packaging/windows/runtime_hooks/portable_runtime.py" in spec

    webrtcvad_hook = (
        repo_root / "packaging/windows/hooks/hook-webrtcvad.py"
    ).read_text(encoding="utf-8")
    assert 'copy_metadata("webrtcvad-wheels")' in webrtcvad_hook

    runtime_hook = (
        repo_root / "packaging/windows/runtime_hooks/portable_runtime.py"
    ).read_text(encoding="utf-8")
    assert "sys.coinit_flags = 0" in runtime_hook
    assert 'os.environ["TCL_LIBRARY"]' in runtime_hook


def test_settings_writer_is_declared_pinned_bundled_and_verified() -> None:
    import inspect

    from voice_muffin.platform.windows import portable_entry

    repo_root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    # The GUI saves the model choice with tomlkit, so every install needs it.
    assert any(item.startswith("tomlkit") for item in project["dependencies"])
    assert any(item.startswith("tomlkit==") for item in project["optional-dependencies"]["release"])
    spec = (repo_root / "packaging/windows/VoiceMuffin.spec").read_text(encoding="utf-8")
    assert '"tomlkit",' in spec
    assert '"tomlkit",' in inspect.getsource(portable_entry._verify_gui_dependencies)


def test_requested_signature_exclusions_and_invalid_signature(tmp_path, monkeypatch):
    import re
    from types import SimpleNamespace

    config = tmp_path / ".signing/signing.toml"
    config.parent.mkdir(parents=True)
    config.write_text('sign_params = "/fd SHA256"\nexpected_signer = "CN=Fixture"\n')
    args, signer = build_release.signing_options(tmp_path)
    assert signer == "CN=Fixture"
    exclusion = re.compile(args[args.index("--signExclude") + 1])
    for name in ("VoiceMuffin.exe", "Squirrel.exe", "Voice Muffin_ExecutionStub.exe", "Update.exe"):
        assert not exclusion.search("C:/Temporary copy/" + name)
    for name in ("phonetics/espeak-ng/libespeak-ng.dll", "_internal/espeak-native/libespeak-ng.dll",
                 "_internal/msvcp140.dll", "_internal/voice_muffin/_hooks_native.cp312-win_amd64.pyd"):
        assert exclusion.search("C:/Temporary copy/" + name)
    exe = tmp_path / "Setup.exe"
    exe.write_bytes(b"fixture")
    monkeypatch.setattr(build_release.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=json.dumps({"status": "NotSigned", "subject": None, "thumbprint": None})
    ))
    with pytest.raises(ValueError, match="Authenticode"):
        build_release.verify_signatures([exe], signer)
    monkeypatch.setattr(build_release.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=json.dumps({"status": "Valid", "subject": "CN=Other", "thumbprint": "AA"})
    ))
    with pytest.raises(ValueError, match="signer"):
        build_release.verify_signatures([exe], signer)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell signature evidence")
def test_azure_signing_preserves_publisher_subject_through_powershell(tmp_path, monkeypatch):
    signer = "CN=Renée Dvořák, C=CA"
    config = tmp_path / ".signing/signing.toml"
    config.parent.mkdir(parents=True)
    metadata = config.with_name("artifact-signing.json")
    metadata.write_text("{}", encoding="utf-8")
    config.write_text(
        f'azure_trusted_sign_file = "{metadata.name}"\nexpected_signer = "{signer}"\n',
        encoding="utf-8",
    )
    args, expected = build_release.signing_options(tmp_path)
    assert args[:2] == ["--azureTrustedSignFile", str(metadata.resolve())]
    assert expected == signer
    monkeypatch.setenv("VM_TEST_SUBJECT", signer)
    run = build_release.subprocess.run

    # Exercise the real PowerShell pipe with a synthetic certificate and a legacy code page.
    def run_with_certificate(command, **kwargs):
        fixture = (
            "[Console]::OutputEncoding=[Text.Encoding]::GetEncoding(437);"
            "function Get-AuthenticodeSignature {param($LiteralPath) "
            "@{Status='Valid';TimeStamperCertificate='fixture';"
            "SignerCertificate=@{Subject=$env:VM_TEST_SUBJECT;Thumbprint='AB'}}};"
        )
        return run([*command[:-1], fixture + command[-1]], **kwargs)

    monkeypatch.setattr(build_release.subprocess, "run", run_with_certificate)
    evidence = build_release.verify_signatures([tmp_path / "VoiceMuffin.exe"], expected)
    assert evidence["files"]["VoiceMuffin.exe"]["subject"] == signer


def test_same_version_collision_refuses_before_preflight(tmp_path, monkeypatch):
    identity = build_release.BuildIdentity("1.2.3", "a" * 40, "a" * 8, False,
                                           datetime.now(UTC), "v1.2.3")
    output = tmp_path / "dist/release/1.2.3"
    output.mkdir(parents=True)
    receipt = output / "release-build.json"
    receipt.write_text("previous completed receipt")
    monkeypatch.setattr(build_release, "read_build_identity", lambda _: identity)
    monkeypatch.setattr(build_release, "preflight", lambda _: pytest.fail("collision reached preflight"))
    with pytest.raises(FileExistsError, match="release-build.json"):
        build_release.build_release(tmp_path)
    assert receipt.read_text() == "previous completed receipt"


def _cpu_wheel_fixture(repo_root: Path, *, extra_member: str | None = None) -> dict[str, str]:
    """Write a stand-in CPU wheel and return its member hashes."""
    from hashlib import sha256

    from voice_muffin.devtools import build_ctranslate2_cpu

    members = {
        "ctranslate2/__init__.py": b"# package",
        "ctranslate2/ctranslate2.dll": b"cpu dll",
        "ctranslate2/_ext.cp312-win_amd64.pyd": b"cpu extension",
        "ctranslate2-4.8.1.dist-info/METADATA": b"Name: ctranslate2",
    }
    if extra_member is not None:
        members[extra_member] = b"unexpected"
    wheel = repo_root / build_ctranslate2_cpu.OUTPUT / build_ctranslate2_cpu.WHEEL_NAME
    wheel.parent.mkdir(parents=True)
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return {name: sha256(data).hexdigest() for name, data in members.items()}


def _write_cpu_pin(snapshot: Path, repo_root: Path, members: dict[str, str], **changes: str) -> None:
    from voice_muffin.devtools import build_ctranslate2_cpu

    wheel = repo_root / build_ctranslate2_cpu.OUTPUT / build_ctranslate2_cpu.WHEEL_NAME
    natives = {name: members[name] for name in ("ctranslate2/ctranslate2.dll",
                                                 "ctranslate2/_ext.cp312-win_amd64.pyd")}
    natives.update(changes)
    catalog = snapshot / "packaging/windows/third-party-sources.json"
    catalog.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_text(json.dumps({"ctranslate2_cpu_wheel": {
        "filename": wheel.name, "sha256": build_release._file_sha256(wheel),
        "native_binary_hashes": natives,
    }}), encoding="utf-8")


def test_ctranslate2_staging_uses_only_the_pinned_cpu_wheel(tmp_path, monkeypatch):
    from voice_muffin.devtools import build_ctranslate2_cpu

    repo_root, snapshot = tmp_path / "repo", tmp_path / "snapshot"
    members = _cpu_wheel_fixture(repo_root)
    # The real check parses PE imports; this fixture covers the pin and staging only.
    monkeypatch.setattr(build_ctranslate2_cpu, "verify_wheel", lambda _wheel: members)
    _write_cpu_pin(snapshot, repo_root, members)

    build_release.stage_ctranslate2_cpu(repo_root, snapshot)

    staged = snapshot / build_release._CTRANSLATE2_VENDOR
    assert (staged / "ctranslate2.dll").read_bytes() == b"cpu dll"
    assert (staged.with_name("ctranslate2-4.8.1.dist-info") / "METADATA").is_file()

    _write_cpu_pin(snapshot, repo_root, members, **{"ctranslate2/ctranslate2.dll": "0" * 64})
    with pytest.raises(ValueError, match="differ from the catalog pin"):
        build_release.stage_ctranslate2_cpu(repo_root, snapshot)
    _write_cpu_pin(snapshot, repo_root, members)
    wheel = repo_root / build_ctranslate2_cpu.OUTPUT / build_ctranslate2_cpu.WHEEL_NAME
    wheel.write_bytes(b"replaced wheel")
    with pytest.raises(RuntimeError, match="unreviewed CPU-only CTranslate2 wheel"):
        build_release.stage_ctranslate2_cpu(repo_root, snapshot)


def test_ctranslate2_staging_rejects_foreign_wheel_members(tmp_path, monkeypatch):
    from voice_muffin.devtools import build_ctranslate2_cpu

    repo_root, snapshot = tmp_path / "repo", tmp_path / "snapshot"
    members = _cpu_wheel_fixture(repo_root, extra_member="sitecustomize.py")
    monkeypatch.setattr(build_ctranslate2_cpu, "verify_wheel", lambda _wheel: members)
    _write_cpu_pin(snapshot, repo_root, members)
    with pytest.raises(ValueError, match="unexpected CTranslate2 wheel member"):
        build_release.stage_ctranslate2_cpu(repo_root, snapshot)


@pytest.mark.parametrize(("name", "relative", "message"), [
    ("ctranslate2\\ctranslate2.dll", "venv/Lib/site-packages/ctranslate2/ctranslate2.dll", "PyPI CTranslate2"),
    ("ctranslate2.models", "venv/Lib/site-packages/ctranslate2/models/__init__.py", "PyPI CTranslate2"),
    ("ctranslate2\\libiomp5md.dll", "snapshot/packaging/windows/vendor/ctranslate2/libiomp5md.dll",
     "Intel OpenMP"),
])
def test_snapshot_analysis_rejects_non_reviewed_ctranslate2_inputs(tmp_path, name, relative, message):
    snapshot = tmp_path / "snapshot"
    toc = tmp_path / "Analysis-00.toc"
    reviewed = snapshot / "packaging/windows/vendor/ctranslate2/__init__.py"
    toc.write_text(repr([("ctranslate2", str(reviewed), "PYMODULE")]), encoding="utf-8")
    collect = toc.with_name("COLLECT-00.toc")
    # MSVC OpenMP sits beside ctranslate2.dll but comes from the official redist.
    redist = tmp_path / "VC/Redist/MSVC/14.51.36231/x64/Microsoft.VC145.OpenMP/vcomp140.dll"
    collect.write_text(repr([("ctranslate2\\_ext.pyd", str(reviewed.with_name("_ext.pyd")), "EXTENSION"),
                             ("ctranslate2\\vcomp140.dll", str(redist), "BINARY")]),
                       encoding="utf-8")
    build_release.assert_snapshot_analysis(toc, snapshot)

    kind = "PYMODULE" if name.endswith("models") else "BINARY"
    collect.write_text(repr([(name, str(tmp_path / relative), kind)]), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        build_release.assert_snapshot_analysis(toc, snapshot)


def test_notices_and_distribution_list_cover_only_shipped_packages(tmp_path, monkeypatch):
    from pathlib import PurePosixPath

    site = tmp_path / "site-packages"

    class FakeDistribution:
        def __init__(self, name: str, files: list[str]) -> None:
            self.metadata = {"Name": name}
            self.version = "1.0"
            self.files = [PurePosixPath(f) for f in files]
            for relative in files:
                (site / relative).parent.mkdir(parents=True, exist_ok=True)
                (site / relative).write_text(name, encoding="utf-8")

        def locate_file(self, path: PurePosixPath) -> Path:
            return site / path

    distributions = [
        FakeDistribution("shipped", ["shipped/__init__.py", "shipped-1.0.dist-info/LICENSE"]),
        FakeDistribution("unshipped", ["unshipped/__init__.py", "unshipped-1.0.dist-info/LICENSE"]),
        FakeDistribution("faster-whisper", ["faster_whisper-1.2.1.dist-info/LICENSE"]),
        FakeDistribution("ctranslate2", ["ctranslate2/__init__.py", "ctranslate2-4.8.1.dist-info/LICENSE"]),
    ]
    monkeypatch.setattr(build_release.importlib.metadata, "distributions", lambda: distributions)
    inputs = [("shipped", site / "shipped/__init__.py", "PYMODULE"),
              ("ctranslate2", site / "ctranslate2/__init__.py", "PYMODULE")]

    shipped, owners = build_release.shipped_distributions(inputs)
    # The venv's PyPI CTranslate2 must never be credited as the shipped build.
    assert set(shipped) == {"shipped", "faster-whisper"}
    assert set(owners.values()) == {"shipped", "ctranslate2"}

    bundle = tmp_path / "bundle"
    (bundle / "sources").mkdir(parents=True)
    build_release.copy_distribution_notices(bundle, shipped)
    copied = {p.relative_to(bundle / "THIRD-PARTY-NOTICES").parts[0]
              for p in (bundle / "THIRD-PARTY-NOTICES").rglob("*") if p.is_file()}
    assert copied == {"shipped", "faster-whisper"}
    listed = json.loads((bundle / "sources/python-distributions.json").read_text(encoding="utf-8"))
    assert set(listed) == {"shipped", "faster-whisper", "ctranslate2"}
    assert "CPU-only" in listed["ctranslate2"]
