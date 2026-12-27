# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage pinned eSpeak binaries, pronunciation data, notices and matching sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import PronunciationService

DOWNLOADS = {
    "espeak-ng.msi": (
        "https://github.com/espeak-ng/espeak-ng/releases/download/1.52.0/espeak-ng.msi",
        "7f673c709ea5dd579d3b5ebb98688cc575328a6ab7438d2bc405b88cedaeafb9",
    ),
    "espeak-ng-1.52.0.tar.gz": (
        "https://codeload.github.com/espeak-ng/espeak-ng/tar.gz/refs/tags/1.52.0",
        "bb4338102ff3b49a81423da8a1a158b420124b055b60fa76cfb4b18677130a23",
    ),
    "phonemizer-3.3.0.tar.gz": (
        ("https://files.pythonhosted.org/packages/c4/ff/"
         "3574c55a71b42ad6944a5bf0a7d59f0251ea2ba47e51a5c4005e32e9145c/phonemizer-3.3.0.tar.gz"),
        "5e0c38122effe0b331a24e674aff256874ece169d70a9cf1120337b56f8e3d0c",
    ),
}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_stage(root: Path) -> dict[str, object]:
    """Reject missing, altered or unexpected native/source files before packaging."""
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(root).as_posix(): sha256(p)
              for p in root.rglob("*") if p.is_file() and p.name != "MANIFEST.json"}
    if manifest["files"] != actual:
        raise RuntimeError("phonetics staging differs from MANIFEST.json; run prepare_phonetics")
    for required in ("libespeak-ng.dll", "espeak-ng-data/phontab", "espeak-ng-data/en_dict",
                     "sources/espeak-ng-1.52.0.tar.gz", "sources/phonemizer-3.3.0.tar.gz"):
        if required not in actual:
            raise RuntimeError(f"phonetics staging is missing {required}")
    for filename, (_, digest) in DOWNLOADS.items():
        if filename.endswith(".tar.gz") and actual[f"sources/{filename}"] != digest:
            raise RuntimeError(f"phonetics source checksum mismatch: {filename}")
    return manifest


def prepare(repo: Path, *, offline: bool = False) -> Path:
    """Extract the official MSI administratively; never install eSpeak system-wide."""
    if sys.platform != "win32":
        raise RuntimeError("Windows native staging requires Windows; use system eSpeak on Linux")
    downloads = repo / "build/phonetics-downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in DOWNLOADS.items():
        path = downloads / name
        if not path.is_file():
            if offline:
                raise RuntimeError(f"offline download cache is missing {path}")
            with urllib.request.urlopen(url, timeout=120) as response, path.open("wb") as output:
                shutil.copyfileobj(response, output)
        if sha256(path) != expected:
            raise RuntimeError(f"download checksum mismatch: {path}")
    extraction = repo / "build/phonetics-extract"
    extraction.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["msiexec.exe", "/a", str(downloads / "espeak-ng.msi"), "/qn",
         f"TARGETDIR={extraction}", "/l*v", str(extraction / "extract.log")],
        check=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    extracted = extraction / "eSpeak NG"
    root = repo / "build/phonetics/espeak-ng"
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(extracted / "libespeak-ng.dll", root)
    shutil.copytree(extracted / "espeak-ng-data", root / "espeak-ng-data", dirs_exist_ok=True)
    sources = root / "sources"
    sources.mkdir(exist_ok=True)
    for filename in DOWNLOADS:
        if filename.endswith(".tar.gz"):
            shutil.copy2(downloads / filename, sources)
    with tarfile.open(sources / "espeak-ng-1.52.0.tar.gz") as archive:
        for name in ("COPYING", "COPYING.APACHE", "COPYING.BSD2", "COPYING.UCD"):
            member = archive.extractfile(f"espeak-ng-1.52.0/{name}")
            if member is None:
                raise RuntimeError(f"source archive is missing {name}")
            (root / name).write_bytes(member.read())
    (root / "NOTICE.txt").write_text(
        "eSpeak NG 1.52.0 and Phonemizer 3.3.0 are GPL-covered components.\n"
        "The accompanying archives contain their unmodified corresponding source,\n"
        "license notices and build instructions (including eSpeak's CMake and Windows files).\n"
        "The official MSI was administratively extracted; no code patches were applied.\n"
        "Voice Muffin's corresponding source and build configuration accompany the bundle\n"
        "in sources/voice-muffin.zip. Distribution of the combined program must comply\n"
        "with GPLv3; the GPL text is in COPYING. RapidFuzz is MIT-licensed.\n",
        encoding="utf-8",
    )
    service = PronunciationService(PhoneticsConfig(
        library_path=str(root / "libespeak-ng.dll"), data_path=str(root / "espeak-ng-data"),
    ))
    if not all(service.pronounce(("right", "write"))):
        raise RuntimeError("staged eSpeak returned empty pronunciations")
    manifest = {
        "espeak_version": "1.52.0", "backend": service.provider.identity,
        "downloads": {name: {"url": url, "sha256": digest}
                      for name, (url, digest) in DOWNLOADS.items()},
        "files": {p.relative_to(root).as_posix(): sha256(p)
                  for p in sorted(root.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"},
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_stage(root)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(prepare(Path(__file__).resolve().parents[3], offline=args.offline))


if __name__ == "__main__":
    main()
