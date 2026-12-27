# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Prepare digest-pinned corresponding-source archives for the Windows release."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlopen

from voice_muffin.release_integrity import (
    hash_file,
    reviewed_native_filename,
    source_archive_filename,
)

CATALOG = Path("packaging/windows/third-party-sources.json")
CACHE = Path("build/release/third-party-sources")


def source_records(catalog: Path) -> list[dict[str, str]]:
    data: Any = json.loads(catalog.read_text(encoding="utf-8"))
    if data["schema"] != "voice-muffin.third-party-source-cache.v1":
        raise ValueError("unsupported third-party source catalog")
    records: list[dict[str, str]] = data["archives"]
    if not records or len({r["filename"] for r in records}) != len(records):
        raise ValueError("missing or duplicate third-party source archives")
    for record in records:
        name, sha, url = record["filename"], record["sha256"], urlparse(record["url"])
        if (not source_archive_filename(name)
                or not re.fullmatch(r"[a-f0-9]{64}", sha)
                or url.scheme != "https"
                or url.netloc not in {"files.pythonhosted.org", "codeload.github.com", "deb.debian.org"}):
            raise ValueError(f"unreviewed third-party source record: {name}")
        if "distribution" not in record and ("native_component" not in record
                or url.netloc not in {"deb.debian.org", "codeload.github.com"}):
            raise ValueError(f"missing reviewed source component: {name}")
    return records


def verify_source_archive(path: Path, record: dict[str, str]) -> None:
    if not path.is_file() or hash_file(path) != record["sha256"]:
        raise ValueError(f"Missing or changed source archive {path}; run prepare_release_sources")
    if "distribution" not in record:
        # Debian .dsc and source tarballs were selected by exact binary matches.
        # Their pinned digests are checked here; the installed DLLs below must match too.
        return
    distribution = importlib.metadata.distribution(record["distribution"])
    if distribution.version != record["version"]:
        raise ValueError(f"source archive does not match installed {distribution.metadata['Name']}")
    # Verify the actual Python implementation (and certifi's CA data), not only
    # its declared version; GitHub tags and wheel releases need not be identical.
    with tarfile.open(path, mode="r:gz") as archive:
        members = [m for m in archive.getmembers() if m.isfile()]
        for entry in distribution.files or ():
            if (entry.suffix not in {".py", ".pem"} or ".." in entry.parts
                    or any(p.endswith(".dist-info") or p == "__pycache__" for p in entry.parts)):
                continue
            matches = [m for m in members if m.name.endswith("/" + entry.as_posix())]
            if len(matches) != 1:
                raise ValueError(f"source archive is missing installed file: {entry}")
            stream = archive.extractfile(matches[0])
            if stream is None or stream.read() != Path(str(distribution.locate_file(entry))).read_bytes():
                raise ValueError(f"source archive differs from installed file: {entry}")


def verify_native_binary_inputs(catalog: Path) -> None:
    data = json.loads(catalog.read_text(encoding="utf-8"))
    for name, sha in data["native_binary_hashes"].items():
        if not reviewed_native_filename(name):
            raise ValueError(f"unreviewed native binary name: {name}")
        distribution = importlib.metadata.distribution(name.split("/", 1)[0])
        path = Path(str(distribution.locate_file(name)))
        if hash_file(path) != sha:
            raise ValueError(f"native binary does not match reviewed provenance: {name}")


def prepare(repo: Path, *, offline: bool = False) -> None:
    verify_native_binary_inputs(repo / CATALOG)
    cache = repo / CACHE
    cache.mkdir(parents=True, exist_ok=True)
    for record in source_records(repo / CATALOG):
        path = cache / record["filename"]
        if not path.is_file() and not offline:
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                candidate = Path(temp) / path.name
                with urlopen(record["url"], timeout=60) as response, candidate.open("wb") as output:
                    shutil.copyfileobj(response, output)
                verify_source_archive(candidate, record)
                candidate.rename(path)
        verify_source_archive(path, record)


def copy_release_sources(repo: Path, snapshot: Path, bundle: Path) -> None:
    catalog = snapshot / CATALOG
    verify_native_binary_inputs(catalog)
    destination = bundle / "sources/third-party"
    destination.mkdir(parents=True)
    for record in source_records(catalog):
        source = repo / CACHE / record["filename"]
        verify_source_archive(source, record)
        shutil.copy2(source, destination / source.name)
    shutil.copy2(catalog, destination / "manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.repo_root, offline=args.offline)
    print("Third-party release sources verified")


if __name__ == "__main__":
    main()
