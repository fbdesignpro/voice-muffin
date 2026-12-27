# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Maintainer-only model audit, private rehearsal and anonymous mirror checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any

from voice_muffin.core.model_catalog import CATALOG, MIRROR, SMALL, Asset, File
from voice_muffin.core.model_http import Client, strong, valid_range
from voice_muffin.core.model_integrity import CHUNK, check_file, check_tree, extract, plain


def _empty(path: Path) -> None:
    plain(path).mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"expected empty work directory: {path}")


def _upstream(asset: Asset, name: str) -> str:
    return f"{asset.upstream}/resolve/{asset.revision}/{name}"


def _response(reply: Any) -> dict[str, Any]:
    # Signed redirect targets expire and must not appear in evidence.
    keys = ("ETag", "Content-Length", "Content-Range", "Accept-Ranges")
    return {
        "redirects": reply.redirects, "host": reply.host_name, "status": reply.status,
        "headers": {k: reply.headers.get(k) for k in keys},
    }


def _read(client: Client, url: str, file: File, root: Path) -> dict[str, Any]:
    target = root / file.name
    with client.get(url) as reply:
        if reply.status != 200 or reply.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError(f"{url} unexpected response status={reply.status}")
        remaining = file.size
        with target.open("xb") as output:
            while chunk := reply.read(min(CHUNK, remaining + 1)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError(f"oversize {url}")
                output.write(chunk)
        check_file(target, file)
        return dict(url=url, **asdict(file), **_response(reply))


def _range(client: Client, file: File, full: dict[str, Any], root: Path,
           source: str) -> dict[str, Any]:
    etag = full["headers"]["ETag"]
    result: dict[str, Any] = {"file": file.name, "source": source, "status": "skipped",
                                  "resume": "restart", "reason": "weak_or_absent_etag"}
    if strong(etag):
        offset = file.size - 32
        with client.get(full["url"], offset, etag) as reply:
            result.update(_response(reply))
            if reply.status == 200:
                result.update(reason="range_ignored")
            elif reply.status == 206 and valid_range(reply, offset, file.size, etag):
                with (root / file.name).open("rb") as payload:
                    payload.seek(offset)
                    if payload.read() != reply.read(33):
                        raise ValueError(f"range mismatch: {file.name}")
                result.update(resume="ok", reason="matched")
            else:
                raise ValueError(f"contradictory range response: {result}")
    print("mirror_range", *(f"{k}={v}" for k, v in result.items()))
    return result


def _report(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def audit(asset: Asset, compare: Path, work: Path) -> None:
    if asset.kind == "runtime":
        raise ValueError("use gpu_rehearsal audit for the runtime")
    if work.resolve().is_relative_to(compare.resolve()):
        raise ValueError("audit work overlaps comparison tree")
    check_tree(compare, asset.files, source=True)
    _empty(work)
    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(), "asset": asdict(asset),
        "local": str(compare.resolve()), "reads": [], "probes": [],
    }
    for number in (1, 2):
        client = Client()
        root = work / str(number)
        _empty(root)
        if asset.archives:
            archive = asset.archives[0]
            record = _read(client, asset.upstream, archive.file, root)
            payload = root / "payload"
            extract(root / archive.file.name, archive, payload)
            records = [record]
        else:
            payload = root
            records = [_read(client, _upstream(asset, f.name), f, root) for f in asset.files]
        check_tree(payload, asset.files)
        report["reads"].append(records)
        _report(work / "report.json", report)
    for file in asset.files:
        print(f"mirror_audit file={file.name} reads=2 local=ok size=ok sha256=ok")
    if asset.id == SMALL.id:
        report["probes"] = [_range(client, f, record, root, "huggingface")
                            for f, record in zip(asset.files, records, strict=True)]
    report["passed"] = True
    _report(work / "report.json", report)


def companions() -> dict[str, bytes]:
    license_path = Path(__file__).resolve().parents[3] / (
        "packaging/windows/notices/faster-whisper-base.en/LICENSE")
    provenance = {
        "model": "OpenAI Whisper Small.en", "conversion": SMALL.publisher,
        "attribution": SMALL.attribution, "license": SMALL.license,
        "upstream": SMALL.upstream, "commit": SMALL.revision,
        "files": [{"url": _upstream(SMALL, f.name), "sha256": f.sha256, "bytes": f.size}
                  for f in SMALL.files],
    }
    return {
        "SHA256SUMS": "".join(f"{f.sha256}  {f.name}\n" for f in SMALL.files).encode(),
        "LICENSE": license_path.read_text(encoding="utf-8").encode(),
        "NOTICE": (f"{SMALL.attribution}\n{SMALL.upstream}\n"
                   "https://huggingface.co/openai/whisper-small.en\n").encode(),
        "PROVENANCE.json": (json.dumps(provenance, indent=2) + "\n").encode(),
    }


def release_files() -> tuple[File, ...]:
    return (*SMALL.files, *(File(name, len(data), hashlib.sha256(data).hexdigest())
                            for name, data in companions().items()))


def prepare(output: Path) -> None:
    plain(output).mkdir(parents=True)
    client = Client()
    for file in SMALL.files:
        _read(client, _upstream(SMALL, file.name), file, output)
    for name, data in companions().items():
        with (output / name).open("xb") as stream:
            stream.write(data)
    check_tree(output, release_files())


def verify(work: Path, *, local: bool = False) -> None:
    _empty(work)
    source = "loopback" if local else "github"
    client = Client(fixture=local)
    base = "http://127.0.0.1:18412" if local else MIRROR
    reads = []
    for file in release_files():
        reads.append(_read(client, f"{base}/{file.name}", file, work))
        print(f"mirror_verify file={file.name} source={source} anonymous=True size=ok sha256=ok")
    check_tree(work, release_files())
    probes = [] if local else [_range(client, f, record, work, source)
                               for f, record in zip(SMALL.files, reads)]
    _report(work / "report.json", {"reads": reads, "probes": probes})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "prepare", "rehearse", "verify"):
        sub = commands.add_parser(name)
        sub.add_argument("--model", required=True,
                         choices=tuple(a.id for a in CATALOG.values() if a.kind != "runtime") if name == "audit" else (SMALL.id,))
        if name == "prepare":
            sub.add_argument("--output", required=True, type=Path)
        elif name == "verify":
            sub.add_argument("--anonymous", required=True, action="store_true")
            sub.add_argument("--work", type=Path)
        else:
            sub.add_argument("--work", required=True, type=Path)
            sub.add_argument("--compare" if name == "audit" else "--assets", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            audit(CATALOG[args.model], args.compare, args.work)
        elif args.command == "prepare":
            prepare(args.output)
        elif args.command == "verify":
            import tempfile
            work = args.work or Path(tempfile.mkdtemp(prefix="mirror-verify-"))
            print(f"Evidence in {work}")
            verify(work)
        else:
            from .model_rehearsal import rehearse
            _empty(args.work)
            rehearse(args.assets.resolve(), args.work.resolve())
    except (OSError, ValueError, HTTPException, zipfile.BadZipFile, RuntimeError) as exc:
        print(f"mirror_error {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
