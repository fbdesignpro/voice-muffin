# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Worker-facing local inspection, space planning, explicit download and offline installation."""

from __future__ import annotations

import errno
import os
import shutil
import sys
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from .model_catalog import SMALL, SMALL_DEFAULT, SMALL_FIXTURE, Asset
from .model_http import Client
from .model_integrity import CHUNK, check_tree, extract, plain
from .model_locks import Busy
from .model_paths import ModelResolution, ModelSearchRoots, default_small, resolve_model
from .model_store import Event, Inspection, Lease, Sink, Store, log_event
from .model_transfer import Staged, Stop, Transfer, inspect_input

RESERVE = 16 * CHUNK


@dataclass(frozen=True)
class Local:
    result: str
    managed: Inspection | None
    flat: ModelResolution | None
    pin_error: str | None
    inputs: tuple[Staged, ...]


@dataclass(frozen=True)
class Plan:
    asset: Asset
    local: Local
    result: str
    remaining_bytes: int
    resumable_bytes: int
    required_bytes: int
    available_bytes: int
    volume: str
    explanation: str
    offending_path: Path | None = None
    destination: Path | None = None

    @property
    def enabled(self) -> bool:
        return self.result == "ready"


@dataclass(frozen=True)
class Outcome:
    result: str
    detail: Event
    lease: Lease | None = None


def _free(path: Path) -> int:
    return shutil.disk_usage(path).free


class Downloads:
    def __init__(self, profile: Path, application: Path, asset: Asset = SMALL, *,
                 configured: str = SMALL_DEFAULT, client: Client | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 free: Callable[[Path], int] = _free, emit: Sink = log_event,
                 cancelled: Callable[[], bool] = lambda: False):
        self.asset = asset
        self.store = Store(profile, asset, emit)
        self.roots = ModelSearchRoots(application, profile)
        self.configured = configured
        self.custom = asset.id == SMALL.id and not default_small(configured)
        self.client = client
        self.free = free
        self.clock = clock
        self.sleep = sleep
        self.cancelled = cancelled

    def _staged(self) -> tuple[Staged, ...]:
        return tuple(inspect_input(self.store, i, file)
                     for i, file in enumerate(self.asset.inputs))

    def inspect(self) -> Local:
        managed = None if self.custom else self.store.inspect()
        flat = None
        error = None
        if managed and managed.result in ("selected", "verification_pending"):
            result: str = "installed" if managed.result == "selected" else managed.result
            return Local(result, managed, None, None, ())
        inputs = () if self.custom else self._staged()
        if self.asset.id == SMALL.id:
            flat = resolve_model(self.configured, "whisper", self.roots, managed=False)
            if flat.path:
                try:
                    check_tree(flat.path, self.asset.files, source=True)
                except (OSError, ValueError) as exc:
                    error = str(exc)
            else:
                error = flat.failure_detail()
            if self.custom or error is None:
                return Local("custom_path" if self.custom else "reusable", managed, flat, error, inputs)
        result = "missing"
        if managed and managed.result != "missing":
            result = "corrupt"
        elif flat and flat.path:
            result = "conflicting"
        elif any(item.result != "missing" for item in inputs):
            result = "partial"
        return Local(result, managed, flat, error, inputs)

    def _paths(self) -> list[Path]:
        root = self.store.root
        token = "0" * 32
        return [
            root / "active.json.000000000000.tmp",
            root / "state" / token / "verified.json.000000000000.tmp",
            self.store.control / "huggingface.json.000000000000.tmp",
            self.store.stage / f"{len(self.asset.inputs)}.json.000000000000.tmp",
            *(root / "versions" / token / file.name for file in self.asset.files),
        ]

    def _available(self) -> int:
        path = plain(self.store.root)
        while not path.exists():
            path = path.parent
        return self.free(path)

    @property
    def overhead(self) -> int:
        # Include allocation rounding, state, checkpoints and temporary marker siblings.
        return RESERVE + 65536 * (12 + len(self.asset.files) + 2 * len(self.asset.inputs))

    def plan(self, *, repair: bool = False, local_tree: bool = False) -> Plan:
        local = self.inspect()
        available = self._available()
        volume = self.store.root.anchor
        if self.custom or (not repair and not local_tree and
                           local.result in ("installed", "reusable", "verification_pending")):
            status = "reusable" if self.custom and not local.pin_error else local.result
            return Plan(self.asset, local, status, 0, 0, 0, available, volume,
                        f"Restore {SMALL_DEFAULT} for managed installation." if self.custom else "",
                        destination=local.flat.path if local.flat else self.store.root)
        staged = self._staged() if repair and not local_tree else local.inputs
        if repair and not local_tree:
            # A failed full verification may still look pending to read-only inspection.
            local = replace(local, result="corrupt", inputs=staged)
        missing = [i for i in staged if i.result != "verified"] if not local_tree else []
        remaining = sum(i.file.size for i in missing)
        resumable = sum(i.offset for i in missing)
        peak = remaining + sum(f.size for f in self.asset.files) + self.overhead
        longest = max(self._paths(), key=lambda p: len(str(p).encode("utf-16-le")))
        too_long = sys.platform == "win32" and len(str(longest).encode("utf-16-le")) >= 520
        result = "path_too_long" if too_long else "insufficient_space" if available < peak else "ready"
        return Plan(self.asset, local, result, remaining, resumable, peak, available, volume,
                    "Managed Small takes precedence on subsequent default lookup."
                    if self.asset.id == SMALL.id else "Both runtime wheels install together.",
                    longest if too_long else None, self.store.root)

    def _check(self, needed: int = 0) -> None:
        if self.cancelled():
            raise Stop("cancelled")
        if needed:
            available = self._available()
            if available < needed:
                raise Stop("insufficient_space", required_bytes=needed, available_bytes=available,
                           volume=self.store.root.anchor)

    def fetch(self, *, repair: bool = False, approved: Plan | None = None) -> Outcome:
        """Explicit retry uses the same entry point. It never switches a running model."""
        return self._run(None, repair, approved)

    def install(self, source: Path) -> Outcome:
        """Import a pinned local inventory. The caller's tree is never staging."""
        return self._run(source, True)

    def _run(self, source: Path | None, repair: bool, approved: Plan | None = None) -> Outcome:
        try:
            outcome = self._execute(source, repair, approved)
        except Stop as exc:
            outcome = Outcome(exc.result, exc.detail)
        except Busy as exc:
            outcome = Outcome("lock_conflict", {"error": str(exc)})
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            status = "local_error"
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                status = "disk_full"
            elif isinstance(exc, PermissionError):
                status = "permission_denied"
            outcome = Outcome(status, {"error": f"{type(exc).__name__}: {exc}"})
        self.store.event(outcome.result, terminal=True, **outcome.detail)
        return outcome

    def _execute(self, source: Path | None, repair: bool, approved: Plan | None) -> Outcome:
        self._check()
        offer = self.plan(repair=repair, local_tree=source is not None)
        if offer.result in ("installed", "verification_pending"):
            current = self.store.inspect(use=True)
            if current.lease:
                return Outcome("installed", {"path": str(current.path)}, current.lease)
            raise Stop("corrupt", error=current.error)
        if not offer.enabled:
            raise Stop(offer.result, required_bytes=offer.required_bytes,
                       available_bytes=offer.available_bytes, volume=offer.volume,
                       path=str(offer.offending_path or (offer.local.flat and offer.local.flat.path)))
        if source is not None:
            if any(".managed" in map(os.path.normcase, p.parts)
                   for p in (source.absolute(), source.resolve())):
                raise ValueError("managed storage cannot be imported")
            check_tree(source, self.asset.files, source=True)
        with self.store.writer():
            prior = self.store.prior()
            self._check(offer.required_bytes)
            expanded = sum(f.size for f in self.asset.files)
            staged: tuple[Staged, ...] = ()
            if source is None:
                plain(self.store.stage).mkdir(parents=True, exist_ok=True)
                pending = self._staged()
                remaining = sum(i.file.size for i in pending if i.result != "verified")
                # Recheck inside the writer lock. Another process may have consumed staging.
                if approved is not None and (self.asset != approved.asset
                        or remaining > approved.remaining_bytes
                        or any(i.result != "verified" and i.file not in {
                            a.file for a in approved.local.inputs if a.result != "verified"
                        } for i in pending)):
                    raise Stop("approval_changed")
                self._check(remaining + self.overhead + expanded)

                def transfer_space(current: int) -> None:
                    self._check(self.overhead + expanded + remaining + current if current else 0)

                client = self.client or Client(fixture=SMALL_FIXTURE)
                transfer = Transfer(self.store, client, transfer_space, self.clock, self.sleep)
                for index, item in enumerate(pending):
                    if item.result != "verified":
                        remaining -= item.file.size
                    transfer.fetch(index, item.file)
                staged = self._staged()
                if any(item.result != "verified" for item in staged):
                    raise ValueError("staged bytes changed")
            self._check(self.overhead + expanded)

            def populate(destination: Path) -> None:
                left = expanded

                def extraction_space(count: int) -> None:
                    nonlocal left
                    self._check(self.overhead + left)
                    left -= count

                if source is None and self.asset.archives:
                    for item, archive in zip(staged, self.asset.archives, strict=True):
                        extract(item.path, archive, destination, check=extraction_space)
                    return
                for index, file in enumerate(self.asset.files):
                    target = plain(destination / file.name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = source / file.name if source is not None else staged[index].path
                    with plain(src).open("rb") as reader, target.open("xb") as output:
                        limit = file.size
                        while chunk := reader.read(min(CHUNK, limit + 1)):
                            limit -= len(chunk)
                            if limit < 0:
                                raise ValueError(f"changed input: {src}")
                            self._check(self.overhead + left)
                            output.write(chunk)
                            left -= len(chunk)
                        output.flush()
                        os.fsync(output.fileno())

            lease = self.store.publish(populate, self._check, prior)
            try:
                for item in staged:
                    item.discard()
            except OSError as exc:
                self.store.event("cleanup_deferred", error=str(exc))
            self.store.cleanup(locked=True)
            return Outcome("installed", {"path": str(lease.path)}, lease)
