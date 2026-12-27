# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hash and verify the release manifest without importing maintainer tooling."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from voice_muffin.core import model_catalog
from voice_muffin.core.model_integrity import check_tree
from voice_muffin.release_identity import BUILD_SCHEMA, PACK_ID, UPDATE_URL, is_pack_version

VOSK_MODEL = Path("models/vosk/vosk-model-small-en-us-0.15")
WHISPER_MODEL = Path("models/whisper/base.en")
# Official MSVC runtime file -> its location under _internal. ctypes loads
# ctranslate2.dll with LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, which ignores the
# bootloader's SetDllDirectory(_internal), so OpenMP must sit beside it.
MSVC_DLLS = {
    "msvcp140.dll": "msvcp140.dll",
    "msvcp140_1.dll": "msvcp140_1.dll",
    "vcruntime140.dll": "vcruntime140.dll",
    "vcruntime140_1.dll": "vcruntime140_1.dll",
    "vcomp140.dll": "ctranslate2/vcomp140.dll",
}
NATIVE_NAME = "_hooks_native.cp312-win_amd64.pyd"


def msvc_redist_file(crt_dir: Path, name: str) -> Path:
    """Locate a runtime DLL beside the selected Microsoft.VC*.CRT redist folder."""
    if name == "vcomp140.dll":
        # The CPU-only CTranslate2 build uses MSVC OpenMP, shipped in the sibling
        # Microsoft.VC*.OpenMP folder of the same redistributable version.
        return crt_dir.with_name(crt_dir.name.removesuffix(".CRT") + ".OpenMP") / name
    return crt_dir / name


def source_archive_filename(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_.+-]+(?:\.tar\.(?:gz|xz|bz2)(?:\.asc)?|\.dsc)", name))


def reviewed_native_filename(name: str) -> bool:
    return bool(re.fullmatch(r"(?:vosk|ctranslate2)/[A-Za-z0-9_.+-]+\.(?:dll|pyd)", name))


def excluded_windows_payload(filename: str) -> bool:
    """Windows 10/11 supply system DLLs; the CPU/WASAPI bundle needs neither GPU nor ASIO."""
    name = filename.casefold()
    if "." not in name:
        # PyInstaller collects ctypes.CDLL("ucrtbase") under the bare name; the
        # process must use the system CRT it already loaded, never a bundled copy.
        name += ".dll"
    # Intel and NVIDIA runtimes are proprietary; the reviewed CPU-only CTranslate2
    # build uses oneDNN with MSVC OpenMP instead (redistribution review R1).
    return name.endswith(".dll") and (
        name.startswith(("api-ms-win-", "ext-ms-win-", "cudnn", "libiomp", "mkl_", "cublas",
                         "cudart"))
        or name in {"ucrtbase.dll", "dbghelp.dll", "dbgcore.dll"}
        or name.endswith("-asio.dll")
    )


def verify_native_inventory(root: Path) -> None:
    unexpected = sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                        if p.is_file() and (excluded_windows_payload(p.name)
                        or p.name.lower() in {"silero_vad_v6.onnx", "voicemuffinfixture.exe",
                                               "privateclient.exe", "nvblas64_12.dll"}
                        or p.is_relative_to(root / "models/whisper/small.en")
                        or p.is_relative_to(root / "runtimes")
                        or p.suffix.lower() == ".whl"
                        or (p.is_relative_to(root / "_internal")
                            and p.relative_to(root / "_internal").parts[0] in {
                                "av", "av.libs", "onnxruntime", "onnxruntime.libs",
                            })))
    if unexpected:
        raise ValueError(f"excluded Windows payload libraries: {unexpected}")


def hash_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def hash_tree(root: Path) -> dict[str, int | str]:
    """Hash file content and frame each relative path to make trees comparable."""
    digest = hashlib.sha256()
    file_count = total_bytes = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(hash_file(path)))
        file_count += 1
        total_bytes += path.stat().st_size
    return {"sha256": digest.hexdigest(), "file_count": file_count, "size_bytes": total_bytes}


def decoder_record(root: Path, version: str) -> dict[str, Any]:
    from muffin_whisper.probe import SHA256
    from muffin_whisper.protocol import CRT, PROTOCOL

    decoder = root / "decoder"
    internal = decoder / "_internal"
    if (not (decoder / "VoiceMuffinGPU.exe").is_file()
            or (internal / "decoder-version.txt").read_text(encoding="utf-8") != version
            or not (internal / "python312.dll").is_file()
            or any(not (internal / dll).is_file() for dll in CRT)
            or any(p.name.lower().startswith("ctranslate2") for p in decoder.rglob("*"))
            or hash_file(root / "_internal/voice_muffin/probe.pcm") != SHA256):
        raise ValueError("invalid decoder layout or speech sample")
    return {"decoder_pack_version": version, "protocol": PROTOCOL, "abi": "cpython-312",
            "catalog_identity": model_catalog.GPU_RUNTIME.identity, "sample_sha256": SHA256,
            "tree_sha256": hash_tree(decoder)["sha256"]}


def verify_decoder(root: Path) -> dict[str, Any]:
    data = json.loads((root / "BUILD-INFO.json").read_bytes())
    record = decoder_record(root, data["pack_version"])
    if data.get("decoder") != record:
        raise ValueError("decoder manifest differs")
    return record


def verify_build_manifest(root: Path, *, native: dict[str, Any] | None = None,
                          small_fixture: bool = model_catalog.SMALL_FIXTURE) -> dict[str, Any]:
    verify_native_inventory(root)
    manifest = json.loads((root / "BUILD-INFO.json").read_text(encoding="utf-8"))
    if (manifest["schema"] != BUILD_SCHEMA or manifest["pack_id"] != PACK_ID
            or not is_pack_version(manifest["pack_version"])
            or manifest["update_url"] != UPDATE_URL
            or manifest["default_config"] != "config/default.toml"):
        raise ValueError("unsupported or inconsistent release manifest identity")
    if (manifest.get("small_fixture") is not small_fixture
            or (small_fixture and manifest.get("candidate") is not False)):
        raise ValueError("manifest and Small source policy disagree")
    verify_decoder(root)
    for asset in model_catalog.BUNDLED:
        check_tree(root / asset.destination, asset.files)
    if manifest["config_sha256"] != hash_file(root / "config/default.toml"):
        raise ValueError("distributed config hash differs")
    for key, relative in (("immediate_vosk", VOSK_MODEL), ("quality_whisper", WHISPER_MODEL)):
        model = manifest["models"][key]
        if (model["relative_path"] != relative.as_posix()
                or hash_tree(root / relative) != {k: v for k, v in model.items() if k != "relative_path"}):
            raise ValueError(f"distributed model tree differs: {key}")
    phonetics = manifest["phonetics"]
    if phonetics["native"] != hash_tree(root / "phonetics/espeak-ng"):
        raise ValueError("distributed phonetics tree differs")
    dlls = phonetics["runtime_dlls"]
    if set(dlls) != set(MSVC_DLLS):
        raise ValueError("invalid MSVC runtime inventory")
    for name, sha in dlls.items():
        if hash_file(root / "_internal" / MSVC_DLLS[name]) != sha:
            raise ValueError(f"distributed DLL differs: {name}")
    if phonetics["collected_dll_sha256"] != hash_file(root / "_internal/espeak-native/libespeak-ng.dll"):
        raise ValueError("collected eSpeak DLL differs")
    provenance = manifest["native_extension"]
    if native is not None and provenance != native:
        raise ValueError("native extension manifest disagrees with fresh build")
    matches = list(root.rglob(NATIVE_NAME))
    if len(matches) != 1 or hash_file(matches[0]) != provenance["sha256"]:
        raise ValueError("distributed native extension differs from fresh compilation")
    return manifest
