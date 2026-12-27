# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Private, independent publisher audit and frozen decoder proof."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import urllib.request
import zipfile
from email.parser import BytesParser
from pathlib import Path
from typing import Any

from voice_muffin.core.model_catalog import GPU_RUNTIME, Archive
from voice_muffin.core.model_integrity import check_file


def report(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def inspect_wheel(path: Path, archive: Archive) -> dict[str, Any]:
    """Bind distribution metadata and imports to the exact reviewed wheel."""
    check_file(path, archive.file)
    distribution = archive.file.name.split("-")[0]
    prefix = f"{distribution}-{archive.version}.dist-info/"
    with zipfile.ZipFile(path) as wheel:
        parse = BytesParser().parsebytes
        metadata = parse(wheel.read(prefix + "METADATA"))
        tags = parse(wheel.read(prefix + "WHEEL")).get_all("Tag")
        if (metadata["Name"].replace("-", "_") != distribution
                or metadata["Version"] != archive.version or tags != ["-".join(archive.tags or ())]):
            raise ValueError(f"unexpected wheel metadata: {path}")
        selected = {}
        imports = {}
        for member in archive.members:
            name = member.path
            size = wheel.getinfo(name).file_size
            with wheel.open(name) as stream:
                digest = hashlib.sha256()
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
                sha = digest.hexdigest()
            if (member.installed.name, size, sha) != member.installed.pin():
                raise ValueError(f"unexpected wheel member: {name}")
            selected[name] = [size, sha]
            if name.endswith(".py"):
                imports[name] = sorted({ast.unparse(node) for node in ast.walk(
                    ast.parse(wheel.read(name))) if isinstance(node, (ast.Import, ast.ImportFrom))})
        if set(imports) != {name for name in wheel.namelist() if name.endswith(".py")}:
            raise ValueError("incomplete Python source inventory")
        return {"url": archive.file.sources[0].url, "size": path.stat().st_size,
                    "sha256": archive.file.sha256, "distribution": distribution,
                    "version": metadata["Version"], "tags": tags, "listing": wheel.namelist(),
                    "selected": selected, "imports": imports, "requires": metadata.get_all("Requires-Dist")}


def audit(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=False)
    rows: dict[str, list[Any]] = {}
    for archive in GPU_RUNTIME.archives:
        name = archive.file.name
        rows[name] = []
        for attempt in ("first", "second"):
            path = work / attempt / name
            path.parent.mkdir(exist_ok=True)
            url = archive.file.sources[0].url
            request = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
            with urllib.request.urlopen(request, timeout=60) as response, path.open("xb") as out:
                if response.url != url or int(response.headers["Content-Length"]) != archive.file.size:
                    raise ValueError(f"unexpected publisher response: {url}")
                shutil.copyfileobj(response, out, length=1024 * 1024)
            rows[name].append(inspect_wheel(path, archive))
            report(work / "report.json", rows)
        if rows[name][0] != rows[name][1]:
            raise ValueError(f"independent reads differ: {name}")
        print(f"gpu_archive file={name} reads=2 size=ok sha256=ok members=ok", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("audit").add_argument("--work", type=Path, required=True)
    proof = commands.add_parser("prove")
    for option in ("work", "audit", "base", "small"):
        proof.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit":
        audit(args.work.resolve())
    else:
        from .gpu_proof import prove
        prove(args.work.resolve(), args.audit.resolve(), args.base.resolve(), args.small.resolve())


if __name__ == "__main__":
    main()
