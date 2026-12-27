# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sequential, explicit transfers. Only remote failures may advance to another source."""

from __future__ import annotations

import hashlib
import math
import os
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import URLError

from .model_catalog import File, Source
from .model_http import Client, ProtocolError, strong, valid_range
from .model_integrity import CHUNK, digest, plain
from .model_store import Event, Store, atomic, read_json


class Stop(Exception):
    def __init__(self, result: str, **detail: Any):
        self.result = result
        self.detail = detail
        super().__init__(result)


class Remote(Exception):
    def __init__(self, result: str, *, retry: bool = False, clean: bool = False,
                 discard: bool = False, **detail: Any):
        self.result = result
        self.retry = retry
        self.clean = clean
        self.discard = discard or clean
        self.detail = detail
        super().__init__(result)


def _network_error(exc: Exception) -> Remote:
    reason = exc.reason if isinstance(exc, URLError) else exc
    retry = isinstance(reason, (OSError, IncompleteRead)) and not isinstance(reason, ssl.SSLError)
    return Remote("network_error", retry=retry, error=f"{type(reason).__name__}: {reason}")


def retry_after(header: str | None, now: float, *, default: float = 60) -> float:
    if header:
        try:
            if header.isascii() and header.isdigit():
                return float(int(header))
            return max(0.0, parsedate_to_datetime(header).timestamp() - now)
        except (TypeError, ValueError, OverflowError, OSError):
            pass
    return default


@dataclass(frozen=True)
class Staged:
    file: File
    path: Path
    result: str
    offset: int = 0
    state: Event | None = None
    error: str | None = None

    @property
    def metadata(self) -> Path:
        return self.path.with_suffix(".json")

    def discard(self) -> None:
        plain(self.path).unlink(missing_ok=True)
        plain(self.metadata).unlink(missing_ok=True)


def binding(store: Store, file: File, source: Source) -> Event:
    return {"identity": store.asset.identity, "source": source.service, "url": source.url,
                "size": file.size, "sha256": file.sha256}


def inspect_input(store: Store, index: int, file: File) -> Staged:
    path = plain(store.stage / f"{index}.part")
    try:
        length = path.stat().st_size
    except FileNotFoundError:
        return Staged(file, path, "missing")
    # A crash between the final flush and metadata replacement can leave a complete file.
    if length == file.size:
        actual = digest(path)
        if actual == file.sha256:
            return Staged(file, path, "verified")
        return Staged(file, path, "corrupt", error=f"expected={file.sha256} actual={actual}")
    try:
        data = read_json(path.with_suffix(".json"))
        if (0 < length < file.size and data.get("offset") == length
                and isinstance(data.get("etag"), str) and strong(data["etag"])
                and any(binding(store, file, source).items() <= data.items() for source in file.sources)
                and data.get("prefix") == digest(path)):
            return Staged(file, path, "partial", length, data)
    except (FileNotFoundError, ValueError):
        pass
    return Staged(file, path, "corrupt", error=f"invalid prefix or state at {length} bytes")


class Transfer:
    def __init__(self, store: Store, client: Client, check: Callable[[int], None],
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self.store = store
        self.client = client
        self.check = check
        self.clock = clock
        self.sleep = sleep
        self.progress_at = -math.inf
        self.evidence: Event = {}

    def _expiry(self, path: Path) -> float:
        try:
            value = read_json(path)["expires_utc"]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"invalid cooldown: {path}")
            return float(value)
        except FileNotFoundError:
            return 0
        except KeyError as exc:
            raise ValueError(f"invalid cooldown: {path}") from exc

    def _event(self, result: str, **fields: Any) -> None:
        self.store.event(result, **(self.evidence | fields))

    def fetch(self, index: int, file: File) -> None:
        expiries: list[float] = []
        reason = "no_source"
        for i, source in enumerate(file.sources):
            cooldown = self.store.control / f"{source.service}.json"
            restarted = False
            for attempt in (1, 2, 3):
                self.check(0)
                item = inspect_input(self.store, index, file)
                if item.result == "verified":
                    self.store.event("reused", file=file.name, expected_bytes=file.size)
                    return
                self.evidence = {
                    "file": file.name, "source": source.service, "attempt": attempt,
                    "expected_bytes": file.size, "transferred": 0, "offset": 0,
                }
                expiry = self._expiry(cooldown)
                if expiry > self.clock():
                    expiries.append(expiry)
                    reason = "cooldown"
                    self._event(reason, retry_at=expiry, action=(
                        "next_source" if i + 1 < len(file.sources) else "retry_available"))
                    break
                state = item.state or {}
                if state.get("url") != source.url:
                    if item.error:
                        self._event("local_corruption", error=item.error, action="restart")
                    item.discard()
                    item = Staged(file, item.path, "missing")
                self.evidence["offset"] = item.offset
                try:
                    self._attempt(item, source, attempt, cooldown)
                except (OSError, Stop) as exc:
                    self._event("local_stop", action="stop", error=f"{type(exc).__name__}: {exc}")
                    raise
                except Remote as failure:
                    reason = failure.result
                    if "retry_at" in failure.detail:
                        expiries.append(failure.detail["retry_at"])
                    if failure.discard:
                        item.discard()
                    retry = attempt < 3 and (failure.retry or (failure.clean and not restarted))
                    action = ("restart" if failure.clean else "retry") if retry else (
                        "next_source" if i + 1 < len(file.sources) else "retry_available")
                    self._event(reason, action=action, **failure.detail)
                    if not retry:
                        break
                    if failure.clean:
                        restarted = True
                    else:
                        for _ in range(10 * attempt):
                            self.check(0)
                            self.sleep(0.1)
                else:
                    self._event("verified", successful_source=source.service, action="continue",
                                expected_sha256=file.sha256, actual_sha256=file.sha256)
                    return
        raise Stop("retry_available", file=file.name, reason=reason,
                   retry_at=min(expiries, default=None))

    def _attempt(self, item: Staged, source: Source, attempt: int, cooldown: Path) -> None:
        etag = (item.state or {}).get("etag", "")
        file = item.file
        try:
            reply = self.client.get(source.url, item.offset, etag)
        except (OSError, HTTPException, ProtocolError, ValueError) as exc:
            raise _network_error(exc) from exc
        with reply:
            status = reply.status
            self.evidence["status"] = status
            headers = reply.headers
            delay = headers.get("Retry-After")
            if status == 429 or (status == 503 and delay is not None):
                now = self.clock()
                wait = retry_after(delay, now, default=60 if status == 429 else 0)
                if status == 429 or wait > attempt:
                    atomic(cooldown, {"expires_utc": now + wait})
                    raise Remote("http_error", retry_at=now + wait)
            if status == 416 or (status == 206 and not valid_range(reply, item.offset, file.size, etag)):
                raise Remote("invalid_range", clean=True, content_range=headers.get("Content-Range"),
                             etag=headers.get("ETag"))
            if status not in (200, 206):
                raise Remote("http_error", retry=500 <= status < 600)
            if headers.get("Content-Encoding", "identity") != "identity":
                raise Remote("unexpected_encoding")
            offset = item.offset if status == 206 else 0
            declared = headers.get("Content-Length")
            if declared is not None and declared != str(file.size - offset):
                raise Remote("length_mismatch", discard=True, actual_bytes=declared,
                             expected_bytes=file.size - offset)
            if offset:
                self._event("resumed", action="append", remaining_bytes=file.size - offset)
            if item.offset and not offset:
                self._event("range_ignored", action="restart", remaining_bytes=file.size)
                item.discard()
            self.evidence["offset"] = offset
            self.check(file.size - offset)
            self._stream(reply, item, source, offset)
        actual = digest(item.path)
        if actual != file.sha256:
            if offset and digest(item.path, offset) != (item.state or {})["prefix"]:
                raise Remote("local_corruption", clean=True)
            raise Remote("hash_mismatch", discard=True, expected_sha256=file.sha256,
                         actual_sha256=actual)

    def _stream(self, reply: Any, item: Staged, source: Source, offset: int) -> None:
        file = item.file
        state = binding(self.store, file, source)
        state["etag"] = reply.headers.get("ETag")
        prefix = hashlib.sha256()
        if offset:
            with plain(item.path).open("rb") as previous:
                while block := previous.read(CHUNK):
                    prefix.update(block)
            if prefix.hexdigest() != (item.state or {})["prefix"]:
                raise Remote("local_corruption", clean=True)
        with plain(item.path).open("ab" if offset else "wb") as output:
            while True:
                remaining = file.size - offset - self.evidence["transferred"]
                self.check(remaining)
                try:
                    block = reply.read(min(CHUNK, remaining + 1))
                except (OSError, HTTPException) as exc:
                    raise _network_error(exc) from exc
                if not block:
                    if remaining:
                        if reply.headers.get("Content-Length"):
                            raise Remote("interrupted", retry=True, actual_bytes=file.size - remaining)
                        raise Remote("length_mismatch", discard=True, actual_bytes=file.size - remaining)
                    return
                if len(block) > remaining:
                    raise Remote("excess_bytes", discard=True,
                                 actual_bytes=file.size - remaining + len(block))
                output.write(block)
                output.flush()
                os.fsync(output.fileno())
                prefix.update(block)
                self.evidence["transferred"] += len(block)
                if strong(state["etag"]):
                    atomic(item.metadata, dict(**state, prefix=prefix.hexdigest(),
                                                offset=offset + self.evidence["transferred"]))
                now = self.clock()
                if now >= self.progress_at:
                    self._event("progress", action="transfer")
                    self.progress_at = now + 0.2
