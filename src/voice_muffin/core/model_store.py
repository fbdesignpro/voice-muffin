# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Immutable managed generations, metadata verification and reader-safe retirement."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

from . import data_lock, file_replace
from .model_catalog import SMALL_FIXTURE, Asset, unique_paths, validate_catalog
from .model_integrity import check_tree, inventory, plain
from .model_locks import Lock

Event = dict[str, Any]
Sink = Callable[[Event], None]
_GENERATION = re.compile("[0-9a-f]{32}")


def log_event(event: Event) -> None:
    logging.getLogger("model_download").info(
        "model_download %s", " ".join(f"{k}={v}" for k, v in event.items()))


def read_json(path: Path) -> Event:
    value = json.loads(plain(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")  # noqa: TRY004 - malformed file
    return value


def atomic(path: Path, data: Event, *, commit: Callable[[Path], None] | None = None) -> None:
    plain(path)
    # An interrupted writer must not block all future commits. Exclusive creation
    # and random sibling names also let two reader processes refresh the cache.
    temp = plain(path.with_name(path.name + "." + uuid.uuid4().hex[:12] + ".tmp"))
    with temp.open("xb") as stream:
        try:
            stream.write(json.dumps(data, sort_keys=True).encode())
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        if commit:
            commit(temp)
        else:
            file_replace.replace_file(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@dataclass(frozen=True)
class Inspection:
    result: Literal['missing', 'incomplete', 'inaccessible', 'selected', 'verification_pending']
    path: Path
    error: str | None = None
    missing: tuple[str, ...] = ()
    lease: Lease | None = None


class Lease:
    """A model selection owns this reference through loading, running and rollback."""

    def __init__(self, store: Store, generation: str, lock: Lock):
        self.store = store
        self.generation = generation
        self.path = store.root / "versions" / generation
        self.lock = lock

    def recheck(self) -> Inspection:
        if self.lock.stream.closed:
            return Inspection("inaccessible", self.path, "released reader")
        return self.store.verify(self, use=True)

    def close(self) -> None:
        if not self.lock.stream.closed:
            self.lock.close()
            self.store.cleanup()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Store:
    def __init__(self, profile: Path, asset: Asset, emit: Sink = log_event):
        if asset.delivery not in ("download", "pypi"):
            raise ValueError("expected managed asset")
        if not profile.is_absolute() or ".." in profile.parts:
            raise ValueError(f"expected absolute profile: {profile}")
        validate_catalog((asset,), fixture=SMALL_FIXTURE)
        self.profile = profile
        self.asset = asset
        self.root = profile / asset.destination
        self.marker = self.root / "active.json"
        self.stage = self.root / "stage"
        self.control = profile / ".downloads"
        self.emit = emit

    def event(self, result: str, **fields: Any) -> None:
        try:
            self.emit(dict(asset=self.asset.id, revision=self.asset.revision, result=result, **fields))
        except Exception:
            # A diagnostic sink must never turn a committed installation into a failure.
            logging.getLogger(__name__).exception("model_download sink failed")

    def writer(self) -> Lock:
        plain(self.profile)
        data_lock.ensure_shared(self.profile)
        plain(self.control).mkdir(parents=True, exist_ok=True)
        return Lock(self.control / "writer.lock", exclusive=True, create=True)

    def _active(self) -> str:
        record = read_json(self.marker)
        generation = record.get("generation")
        if (not isinstance(generation, str) or not _GENERATION.fullmatch(generation)
                or record != self.record(generation)):
            raise ValueError(f"invalid or incompatible marker: {record!r}")
        return generation

    def record(self, generation: str) -> Event:
        return {"generation": generation, "identity": self.asset.identity}

    def _reader(self, generation: str) -> Lease:
        state = self.root / "state" / generation
        return Lease(self, generation, Lock(state / "reader.lock", exclusive=False))

    def inspect(self, *, use: bool = False) -> Inspection:
        """Read-only by default. Never hand off a path that lost the marker race."""
        for _ in range(8):
            target = self.marker
            try:
                generation = self._active()
                target = self.root / "versions" / generation
                if use:
                    data_lock.ensure_shared(self.profile)
                try:
                    lease = self._reader(generation)
                except OSError:
                    if self._active() != generation:
                        continue
                    raise
                retained = False
                try:
                    if self._active() != generation:
                        continue
                    result = self.verify(lease, use=use)
                    if self._active() != generation:
                        continue
                    retained = result.lease is not None
                finally:
                    if not retained:
                        lease.lock.close()
                if retained:
                    self.cleanup()
                return result
            except FileNotFoundError as exc:
                if target == self.marker:
                    return Inspection("missing", target, missing=("active.json",))
                return Inspection("incomplete", target, str(exc))
            except ValueError as exc:
                return Inspection("incomplete", target, str(exc))
            except OSError as exc:
                return Inspection("inaccessible", target, str(exc))
        return Inspection("inaccessible", self.marker, "publication race")

    def _metadata(self, lease: Lease) -> Event:
        names = inventory(lease.path)
        expected = {f.name for f in self.asset.files}
        if names != expected:
            raise ValueError(f"missing={sorted(expected-names)} extra={sorted(names-expected)}")
        files = {}
        for file in self.asset.files:
            path = lease.path / file.name
            info = plain(path).stat()
            if info.st_size != file.size:
                raise ValueError(f"{path}: expected_bytes={file.size} actual_bytes={info.st_size}")
            files[file.name] = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
        return dict(**self.record(lease.generation), files=files)

    def verify(self, lease: Lease, *, use: bool, force: bool = False) -> Inspection:
        cache = self.root / "state" / lease.generation / "verified.json"
        try:
            owner = read_json(cache.parent / "owner.json")
            if owner != self._owner(lease.generation):
                raise ValueError("invalid generation ownership")
            before = self._metadata(lease)
            reason = "installation" if force else "metadata_changed"
            if not force:
                try:
                    cached = read_json(cache)
                    if not all(v[1] and v[3] for v in before["files"].values()):
                        reason = "unreliable_metadata"
                    elif json.dumps(cached, sort_keys=True) == json.dumps(before, sort_keys=True):
                        if use:
                            self.event("cache_hit", generation=lease.generation, hashed_bytes=0)
                        return Inspection("selected", lease.path, lease=lease if use else None)
                except (OSError, ValueError) as exc:
                    reason = str(exc)
                if not use:
                    return Inspection("verification_pending", lease.path, reason)
                self.event("verification_pending", generation=lease.generation, reason=reason,
                           available=False, hashed_bytes=0)
            with ThreadPoolExecutor(1, thread_name_prefix="model-verify") as worker:
                worker.submit(check_tree, lease.path, self.asset.files).result()
            if self._metadata(lease) != before:
                raise ValueError("file metadata changed during verification")
            try:
                atomic(cache, before)
            except OSError as exc:
                self.event("cache_error", generation=lease.generation, error=str(exc))
            self.event("reverified", generation=lease.generation, reason=reason,
                       hashed_bytes=sum(f.size for f in self.asset.files))
            return Inspection("selected", lease.path, lease=lease)
        except (ValueError, FileNotFoundError) as exc:
            return Inspection("incomplete", lease.path, str(exc))
        except OSError as exc:
            return Inspection("inaccessible", lease.path, str(exc))

    def prior(self) -> bytes | None:
        try:
            return plain(self.marker).read_bytes()
        except FileNotFoundError:
            return None

    def _owner(self, generation: str) -> Event:
        return dict(**self.record(generation), inventory=self.asset.identity_record())

    def _owned_names(self, owner: Event, generation: str) -> list[str]:
        # An app update may no longer contain the old pins. Recover the original
        # paths only if the recorded inventory still reproduces the old identity.
        record = owner.get("inventory")
        if (owner.get("generation") != generation or not isinstance(record, str)
                or hashlib.sha256(record.encode()).hexdigest() != owner.get("identity")):
            raise ValueError("invalid ownership")
        try:
            asset_id, _, destination, pins, _ = json.loads(record)
            names = [name for name, _, _ in pins]
        except (ValueError, TypeError) as exc:
            raise ValueError("malformed ownership inventory") from exc
        if (asset_id != self.asset.id or destination != self.asset.destination or not names
                or not all(isinstance(name, str) for name in names)):
            raise ValueError("unexpected owned inventory")
        unique_paths(names)
        return names

    def _allocate(self) -> str:
        for _ in range(16):
            generation = uuid.uuid4().hex
            state = plain(self.root / "state" / generation)
            folder = plain(self.root / "versions" / generation)
            try:
                state.mkdir(parents=True)
                folder.mkdir(parents=True)
            except FileExistsError:
                continue
            if any(p.stat().st_dev != self.profile.stat().st_dev for p in (state, folder)):
                raise OSError("cross-volume generation")
            (state / "reader.lock").touch(exist_ok=False)
            atomic(state / "owner.json", self._owner(generation))
            return generation
        raise FileExistsError("generation collision")

    def publish(self, populate: Callable[[Path], None], check: Callable[[], None],
                prior: bytes | None) -> Lease:
        """Caller holds the writer. Only the marker moves, never a loaded directory."""
        generation = self._allocate()
        lease = self._reader(generation)
        published = False
        try:
            populate(lease.path)
            snapshot = self._metadata(lease)
            result = self.verify(lease, use=True, force=True)
            if result.lease is None:
                raise ValueError(result.error)

            def commit(temp: Path) -> None:
                nonlocal published
                for delay in (0.0, 0.05, 0.2):
                    if delay:
                        time.sleep(delay)
                    if self.prior() != prior or self._metadata(lease) != snapshot:
                        raise ValueError("publication race")
                    check()
                    try:
                        if prior is None:
                            file_replace.move_if_absent(temp, self.marker)
                        else:
                            file_replace.replace_file(temp, self.marker)
                        published = True
                        return
                    except OSError as exc:
                        # move_if_absent can publish a hard link before unlinking
                        # the temporary name fails. Never retire a visible generation.
                        if (self.marker.exists() and temp.exists()
                                and self.marker.samefile(temp)):
                            published = True
                            return
                        if delay == 0.2 or getattr(exc, "winerror", None) not in (5, 32, 33):
                            raise

            try:
                atomic(self.marker, self.record(generation), commit=commit)
            except OSError as exc:
                if not published:
                    raise
                self.event("cleanup_deferred", error=str(exc))
            return lease
        finally:
            if not published:
                lease.lock.close()
                self._retire(generation, unpublished=True)

    def cleanup(self, *, locked: bool = False) -> None:
        # Serialize with publication. The synchronous worker boundary also prevents
        # a follow-up plan from counting free space ahead of real deletion.
        try:
            with ThreadPoolExecutor(1, thread_name_prefix="model-cleanup") as worker:
                worker.submit(self._cleanup, locked).result()
        except (OSError, ValueError, RuntimeError) as exc:
            self.event("cleanup_deferred", error=str(exc))

    def _cleanup(self, locked: bool) -> None:
        if not locked:
            with self.writer():
                self._cleanup(True)
            return
        current = self._active()
        for state in plain(self.root / "state").iterdir():
            if _GENERATION.fullmatch(state.name) and state.name != current:
                self._retire(state.name)

    def authorized_removal(self, readers: ExitStack, kept: list[str]) -> list[Path]:
        """Preflight even the active set. Caller holds exclusive profile and writer locks."""
        files: list[Path] = []
        marker = read_json(self.marker) if plain(self.marker).exists() else None
        matched = marker is None
        states = plain(self.root / "state")
        for state in list(states.iterdir()) if states.exists() else ():
            generation = state.name
            if not _GENERATION.fullmatch(generation):
                kept.append(str(state))
                continue
            owner = read_json(state / "owner.json")
            names = self._owned_names(owner, generation)
            readers.enter_context(Lock(state / "reader.lock", exclusive=True))
            if marker == {"generation": generation, "identity": owner["identity"]}:
                matched = True
            folder = plain(self.root / "versions" / generation)
            if folder.exists():
                for name in inventory(folder):
                    if name in names:
                        files.append(folder / name)
                    else:
                        kept.append(str(folder / name))
            for name in inventory(state):
                if name in {"owner.json", "reader.lock", "verified.json"} or re.fullmatch(
                        r"verified[.]json[.][0-9a-f]{12}[.]tmp", name):
                    files.append(state / name)
                else:
                    kept.append(str(state / name))
        if not matched:
            raise ValueError(f"unowned active marker: {self.marker}")
        if marker:
            files.insert(0, self.marker)
        if plain(self.stage).exists():
            # A numbered file by itself need not belong to a download. Require
            # either the complete pin or a checkpoint bound to a catalog input.
            from .model_transfer import binding, inspect_input

            remaining = inventory(self.stage)
            for index, file in enumerate(self.asset.inputs):
                item = inspect_input(self, index, file)
                checkpoint = False
                if item.metadata.name in remaining:
                    try:
                        data = read_json(item.metadata)
                        checkpoint = any(binding(self, file, source).items() <= data.items()
                                         for source in file.sources)
                    except ValueError:
                        pass
                if checkpoint:
                    files.append(item.metadata)
                    remaining.remove(item.metadata.name)
                if (checkpoint or item.result == "verified") and item.path.name in remaining:
                    files.append(item.path)
                    remaining.remove(item.path.name)
            kept.extend(str(self.stage / name) for name in sorted(remaining))
        return files

    def _retire(self, generation: str, *, unpublished: bool = False) -> None:
        state = self.root / "state" / generation
        folder = self.root / "versions" / generation
        retained = 0
        try:
            plain(state)
            plain(folder)
            owner = read_json(state / "owner.json")
            if folder.exists():
                actual = inventory(folder)
                retained = sum((folder / n).stat().st_size for n in actual)
            else:
                actual = set()
            names = self._owned_names(owner, generation)
            if not actual <= set(names):
                raise ValueError("unexpected files")
            allowed = {"reader.lock", "verified.json", "owner.json"}
            temporaries = {n for n in inventory(state)
                           if re.fullmatch(r"verified[.]json[.][0-9a-f]{12}[.]tmp", n)}
            if not inventory(state) <= allowed | temporaries:
                raise ValueError("unexpected state")
            # Deletion may have stopped after closing and removing the old lock.
            with Lock(state / "reader.lock", exclusive=True, create=not folder.exists()):
                if not unpublished:
                    active = self.inspect()
                    if active.result != "selected" or active.path == folder:
                        raise ValueError(f"no complete active replacement: {active.error}")
                for name in names:
                    path = plain(folder / name)
                    if path.exists():
                        size = path.stat().st_size
                        path.unlink()
                        retained -= size
                for directory in sorted({p for n in names for p in (folder / n).parents
                                         if p.is_relative_to(folder)}, reverse=True):
                    if directory.exists():
                        directory.rmdir()
                for name in temporaries | {"verified.json"}:
                    plain(state / name).unlink(missing_ok=True)
            (state / "reader.lock").unlink()
            (state / "owner.json").unlink()
            state.rmdir()
        except (OSError, ValueError) as exc:
            self.event("cleanup_deferred", generation=generation, error=str(exc),
                       retained_bytes=retained)
