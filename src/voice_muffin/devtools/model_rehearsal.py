# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise pinned Small with disposable loopback servers and a fresh offline process."""

from __future__ import annotations

import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from voice_muffin.core.model_catalog import SMALL, small_sources
from voice_muffin.core.model_download import Downloads
from voice_muffin.core.model_http import Client
from voice_muffin.core.model_integrity import check_tree
from voice_muffin.devtools.model_mirror import release_files, verify


class _Loopback(Client):
    def get(self, url: str, offset: int = 0, validator: str = "") -> Any:
        for file in SMALL.files:
            for pinned, local in zip(file.sources, small_sources(SMALL, file.name, True), strict=True):
                if pinned.url == url:
                    return super().get(local.url, offset, validator)
        raise RuntimeError("unexpected request")


def _print(event: dict[str, Any]) -> None:
    print("model_download", *(f"{k}={v}" for k, v in event.items()), flush=True)


def _offline(work: Path) -> None:
    events: list[dict[str, Any]] = []
    service = Downloads(work / "profile", work / "app", emit=events.append)
    result = service.store.inspect(use=True)
    if not result.lease:
        raise RuntimeError(result)
    result.lease.close()
    for event in events:
        _print(event)
    if len(events) != 1 or events[0]["result"] != "cache_hit" or events[0]["hashed_bytes"]:
        raise RuntimeError("offline reuse did not hit cache")


def rehearse(assets: Path, work: Path) -> None:
    check_tree(assets, release_files())
    helper = Path(__file__).resolve().parents[3] / "tools/testing/model_fixture.py"
    servers = runpy.run_path(str(helper))["servers"]
    for altered in (False, True):
        case = work / ("altered" if altered else "clean")
        case.mkdir()
        source = assets
        if altered:
            source = shutil.copytree(assets, case / "assets")
            with (source / "config.json").open("r+b") as stream:
                byte = stream.read(1)[0]
                stream.seek(0)
                stream.write(bytes([byte ^ 1]))
        with servers(source, case, recovery=False):
            try:
                verify(case / "readback", local=True)
            except ValueError as exc:
                if not altered or "config.json: hash_mismatch" not in str(exc):
                    raise
                print("mirror_rehearsal file=config.json case=altered result=rejected reason=hash_mismatch")
            else:
                if altered:
                    raise RuntimeError("altered read-back accepted")
    with servers(assets, work):
        service = Downloads(work / "profile", work / "app", emit=_print,
                            client=_Loopback(fixture=True))
        first = service.fetch()
        if first.result != "retry_available" or first.detail["reason"] != "hash_mismatch":
            raise RuntimeError(first)
        second = service.fetch()
        if not second.lease:
            raise RuntimeError(second)
        second.lease.close()
        subprocess.run([sys.executable, "-m", __spec__.name if __spec__ else __name__, str(work)],
                       check=True)
    primary = (work / "primary.log").read_text().splitlines()
    mirror = (work / "mirror.log").read_text().splitlines()
    if (primary != [*("/" + f.name for f in SMALL.files), "/config.json"]
            or mirror != ["/config.json"] * 2):
        raise RuntimeError(f"unexpected requests: {primary}, {mirror}")
    print("mirror_rehearsal case=retry primary=2 mirror=2 file=config.json offline_requests=0 result=passed")


if __name__ == "__main__":
    _offline(Path(sys.argv[1]))
