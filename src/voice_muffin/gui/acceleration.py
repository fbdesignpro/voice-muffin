# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Worker-side opt-in and promotion. Only the GUI thread renders messages."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from muffin_whisper.client import discover
from voice_muffin.core.acceleration import Offer, accepted, consent, permitted, selection
from voice_muffin.core.config import SettingsLoad
from voice_muffin.core.model_catalog import BASE, GPU_RUNTIME, SMALL, SMALL_FIXTURE
from voice_muffin.core.model_download import Downloads, Plan
from voice_muffin.core.model_http import InterruptibleClient
from voice_muffin.core.model_integrity import check_tree
from voice_muffin.core.model_paths import ModelResolution
from voice_muffin.core.model_store import Lease
from voice_muffin.recognition.gpu import Decoder, Supervisor, Target, decoder_program

from .presenter import AccelerationMsg


class ExpectedStop(RuntimeError):
    """Work that ended normally before finishing; its text is written for the user."""


def not_installed(*names: str) -> str:
    """What acceleration still lacks, and how to get it."""
    verb, them = ("is", "it") if len(names) == 1 else ("are", "them")
    listed = " and ".join(names)
    return f"{listed[0].upper()}{listed[1:]} {verb} not installed. Choose Retry to download {them}."


def component_name(asset_id: str) -> str:
    return "the GPU runtime" if asset_id == GPU_RUNTIME.id else "Whisper Small"


class AccelerationTask:
    """One controller per retained environment, independent of mic/session generations."""

    def __init__(self, root: Path, profile: Path, settings: SettingsLoad,
                 model: ModelResolution | None, post: Callable[[AccelerationMsg], None],
                 save: Callable[[bool, str | None], SettingsLoad],
                 pause: Callable[[], AbstractContextManager[None]],
                 lost: Callable[[Decoder], None]):
        self.root, self.profile = root, profile
        self.settings, self.model = settings, model
        self.post, self.save, self.pause, self.lost = post, save, pause, lost
        self.supervisor: Supervisor | None = None
        self.offer: Offer | None = None
        self.scope = ""
        self.cancel = threading.Event()
        self.disable = threading.Event()
        self.done = threading.Event()
        self.done.set()
        self.shutdown = False
        self.operation = 0
        self.sequence = 0
        self.last_progress = 0.0
        self.downloading = False
        self.guard = threading.RLock()
        self.logs: dict[str, deque[str]] = {"Downloads": deque(maxlen=1000),
                                            "Acceleration": deque(maxlen=500)}

    def emit(self, event: str, **fields: Any) -> None:
        with self.guard:
            self.sequence += 1
            page = "Downloads" if event == "model_download" else "Acceleration"
            detail = " ".join(f"{k}={v}" for k, v in fields.items())
            self.logs[page].append(f"{event} operation_id={self.operation} seq={self.sequence} {detail}")

    def download_event(self, fields: dict[str, Any]) -> None:
        self.emit("model_download", **fields)
        # Coalesce UI updates independently of the ordered download evidence.
        if fields["result"] == "progress" and time.monotonic() - self.last_progress >= 0.1:
            self.last_progress = time.monotonic()
            label = "GPU runtime" if fields["asset"] == GPU_RUNTIME.id else "Whisper Small"
            done = fields["offset"] + fields["transferred"]
            self.show(f"Downloading {label}: {done / 1e6:,.0f} of "
                      f"{fields['expected_bytes'] / 1e6:,.0f} MB")

    def show(self, text: str, phase: str = "busy", *, offer: Offer | None = None,
             rendered: threading.Event | None = None) -> None:
        active = self.supervisor.active if self.supervisor else None
        if not self.shutdown:
            self.post(AccelerationMsg(self.operation, phase, text, offer,
                                      active.target.name if active else None, self.scope,
                                      self.settings.acceleration.enabled, rendered,
                                      self.downloading))

    def modal(self, text: str, phase: str) -> None:
        # The session must stay stopped until Tk has dismissed the switch dialog.
        rendered = threading.Event()
        self.show(text, phase, rendered=rendered)
        deadline = time.monotonic() + 5
        while not self.shutdown and not rendered.wait(0.05):
            if time.monotonic() >= deadline:
                raise TimeoutError("The recognition switch dialog did not respond")

    def start(self, action: str, spawn: Callable[[Callable[[], None]], None]) -> None:
        with self.guard:
            if self.shutdown:
                return
            if action in {"cancel", "disable"}:
                self.cancel.set()
                if action == "disable":
                    self.disable.set()
                if self.supervisor and self.supervisor.child and not self.supervisor.active:
                    self.supervisor.child.peer.job.close()
                if not self.done.is_set() or action == "cancel":
                    return
            elif not self.done.is_set():
                return
            self.done.clear()
            self.operation += 1
            self.cancel.clear()
            if action != "disable":
                self.disable.clear()
            spawn(lambda: self._run(action))

    def _run(self, action: str) -> None:
        phase, note = "idle", ""
        try:
            if action != "disable":
                phase, note = self._prepare(action)
        except ExpectedStop as exc:
            # A missing download or a cancellation is not a fault: no exception name.
            note = str(exc)
            self.emit("acceleration_stopped", detail=note)
        except Exception as exc:  # noqa: BLE001 - present exact device, network and settings errors.
            note = f"{type(exc).__name__}: {exc}"
            self.emit("acceleration_error", detail=note)
        with self.guard:
            if not self.disable.is_set() or self.shutdown:
                self.done.set()
                self.show(note, phase, offer=self.offer if phase == "offer" else None)
                return
            # Cancellation interrupts the old transfer, not the new drain to CPU.
            self.cancel.clear()
        if not self.shutdown:
            phase = "idle"
            try:
                if self.supervisor:
                    if self.supervisor.active:
                        with self.pause():
                            self.supervisor.close(time.monotonic() + 4)
                    else:
                        self.supervisor.close(time.monotonic() + 4)
                self.emit("quality_switch", reason="disabled", device="cpu")
                # Keep the stored acceptance: turning off must not accept terms never shown.
                self.settings = self.save(False, None)
                note = "GPU-enhanced recognition is off. Downloaded files are kept."
            except Exception as exc:  # noqa: BLE001 - the live state and restart can differ.
                note = f"Could not turn off or save. Restart uses previous settings. {exc}"
        with self.guard:
            self.done.set()
            self.show(note, phase, offer=self.offer if phase == "offer" else None)

    def _prepare(self, action: str) -> tuple[str, str]:
        self.show("Checking NVIDIA acceleration")
        self.scope = selection(self.settings, self.model, self.root)
        automatic = self.scope == "automatic"
        assert self.model and self.model.path
        selected = SMALL if self.scope == SMALL.id else BASE
        target = Target(selected, self.model.path, self.model.lease)
        if not self.supervisor:
            exe, version = decoder_program(self.root)
            self.supervisor = Supervisor(exe, version, self.settings.config, self.emit, self.lost)
        gpu = self.supervisor
        probe = discover(gpu.exe)
        self.emit("gpu_probe", **probe)
        if probe["status"] != "eligible":
            return "unavailable", f"NVIDIA unavailable: {probe}"
        gpu.index = next(d["index"] for d in probe["devices"] if d["eligible"])
        if not automatic or action != "startup" or permitted(self.settings, self.scope):
            if not target.lease:
                check_tree(target.path, selected.files, source=True)
            target.record()
        if action == "startup" and not permitted(self.settings, self.scope):
            return "idle", ("Review updated terms before GPU use." if self.settings.acceleration.enabled
                            else "NVIDIA acceleration available.")
        client = InterruptibleClient(self.cancel, fixture=SMALL_FIXTURE)
        services = [Downloads(self.profile, self.root, asset, emit=self.download_event,
                              configured=self.settings.config.models.whisper_small_path,
                              client=client, cancelled=self.cancel.is_set)
                    for asset in ((GPU_RUNTIME, SMALL) if automatic else (GPU_RUNTIME,))]
        # An initial offer is read-only. Full verification may refresh the cache
        # only on acceptance or once the current terms have been accepted.
        agreed = accepted(self.settings, self.scope)
        plans = tuple(svc.plan() if action == "review" and not agreed
                      else self._plan(svc) for svc in services)
        reviewed = self.offer if action == "accept" else None
        self.offer = None
        if self.cancel.is_set():
            return "idle", "Cancelled"
        if action == "accept":
            if not reviewed or reviewed.scope != self.scope or not all(reviewed.covers(p) for p in plans):
                raise ValueError("The download offer changed. Review it again.")
            self.settings = self.save(True, consent(self.scope))
        elif action != "startup":
            if not agreed or any(p.result == "ready" or p.offending_path
                                 or p.result == "insufficient_space" for p in plans):
                self.offer = Offer(self.scope, plans, terms=not agreed)
                return "offer", "Waiting for your choice."
            if not permitted(self.settings, self.scope):
                # Accepted terms and nothing to fetch: turning it back on asks nothing again.
                self.settings = self.save(True, consent(self.scope))
        if not permitted(self.settings, self.scope):
            raise ValueError("Consent is required")
        if gpu.child and not gpu.active:
            # Retry may proceed only once the previous process has definitely exited.
            gpu.release(time.monotonic() + 2)
        if gpu.runtime and not gpu.active:
            # A repair or a second process may have moved the marker since a failed test.
            gpu.close(time.monotonic() + 2)
        if not gpu.runtime:
            gpu.runtime = self._acquire(services[0], reviewed, plans[0])
            gpu.leases.append(gpu.runtime)
        small: Target | None = None
        if automatic and plans[1].result in ("installed", "reusable", "verification_pending"):
            small = self._small(services[1], reviewed, plans[1])
        if not gpu.active or small:
            with self.pause():
                failure: Exception | None = None
                if small and not gpu.active:
                    # Small is already local: load it directly. Base is only the fallback
                    # if Small fails, not a stepping stone loaded and discarded on every start.
                    try:
                        self._switch(small)
                    except Exception as exc:
                        if self.cancel.is_set() or self.disable.is_set() or gpu.closing.is_set():
                            raise
                        failure = exc
                        self.emit("small_failed_fallback", error=str(exc))
                if not gpu.active:
                    try:
                        self._switch(target)
                    except Exception as exc:
                        if failure is None:
                            raise
                        raise RuntimeError(f"{failure}. Base fallback failed: {exc}") from exc
                if failure is not None:
                    # Base runs on the GPU; report why Small did not, with Retry available.
                    raise RuntimeError(f"Whisper Small failed, using Base: {failure}")
                if small and gpu.active and gpu.active.target.asset != SMALL:
                    self._switch(small)
        if automatic and not small and gpu.active and gpu.active.target.asset == BASE:
            if plans[1].result == "custom_path":
                return "idle", f"custom_path: {plans[1].local.pin_error}"
            small = self._small(services[1], reviewed, plans[1])
            with self.pause():
                self._switch(small)
        if not gpu.active:
            raise RuntimeError("Decoder exited. Retry locally.")
        return "active", "Recognition test passed."

    def _plan(self, svc: Downloads) -> Plan:
        plan = svc.plan()
        if plan.result == "verification_pending" and not self.cancel.is_set():
            self.show(f"Verifying {svc.asset.id}")
            verified = svc.store.inspect(use=True)
            if verified.lease:
                verified.lease.close()
                return svc.plan()
            self.emit("verification_failed", asset=svc.asset.id, error=verified.error)
            return svc.plan(repair=True)
        return plan

    def _switch(self, target: Target) -> None:
        assert self.supervisor
        self.supervisor.switch(target, lambda label: self.modal(label, "switch"),
                               self.cancel.is_set, self.disable.is_set)

    def _small(self, svc: Downloads, approval: Offer | None, plan: Plan) -> Target:
        assert self.supervisor
        if plan.result == "reusable" and plan.local.flat and plan.local.flat.path:
            return Target(SMALL, plan.local.flat.path)
        lease = self._acquire(svc, approval, plan)
        self.supervisor.leases.append(lease)
        return Target(SMALL, lease.path, lease)

    def _acquire(self, svc: Downloads, approval: Offer | None, plan: Plan) -> Lease:
        """A startup or local retry must never open a network connection."""
        if self.cancel.is_set():
            raise ExpectedStop("Cancelled")
        self.show(f"Verifying {svc.asset.id}")
        if plan.result in ("installed", "verification_pending"):
            current = svc.store.inspect(use=True)
            if current.lease:
                return current.lease
            raise ValueError(f"Repair required: {current.error}")
        if approval is None or not approval.covers(plan):
            raise ExpectedStop(not_installed(component_name(svc.asset.id)))
        self.downloading = True
        try:
            result = svc.fetch(repair=plan.local.result == "corrupt", approved=plan)
        finally:
            self.downloading = False
        if not result.lease:
            if result.result == "cancelled":
                raise ExpectedStop("Download cancelled. Choose Retry to resume it.")
            raise RuntimeError(f"{svc.asset.id}: {result.result} {result.detail}")
        return result.lease

    def interrupt(self) -> None:
        self.shutdown = True
        self.cancel.set()
        if self.supervisor:
            self.supervisor.closing.set()
            if self.supervisor.child and self.supervisor.child is not self.supervisor.active:
                self.supervisor.child.peer.job.close()

    def close(self, deadline: float) -> None:
        self.interrupt()
        if not self.done.wait(max(0, deadline - time.monotonic())):
            raise TimeoutError("Acceleration worker did not acknowledge cancellation")
        if self.supervisor:
            self.supervisor.close(deadline)
