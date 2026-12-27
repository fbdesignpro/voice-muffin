# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resident decoder ownership. Only the parent selects models or changes policy."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from muffin_whisper.client import Peer
from muffin_whisper.engine import WHISPER_QUALITY_INITIAL_PROMPT
from muffin_whisper.probe import EXPECTED, SHA256, SIZE, words
from muffin_whisper.protocol import SOURCE_VERSION
from voice_muffin.core.config import AppConfig
from voice_muffin.core.model_catalog import BASE, GPU_RUNTIME, SMALL, Asset
from voice_muffin.core.model_store import Lease

from .quality_whisper import WhisperQualityRecognitionProvider


def decoder_program(root: Path) -> tuple[Path | None, str]:
    """The packaged decoder and its pack version, or None for this checkout's decoder module."""
    if getattr(sys, "frozen", False):
        version = json.loads((root / "BUILD-INFO.json").read_bytes())["pack_version"]
        return root / "decoder/VoiceMuffinGPU.exe", version
    # A source checkout has no frozen decoder; the venv runs muffin_whisper instead.
    return None, SOURCE_VERSION


@dataclass(frozen=True)
class Target:
    asset: Asset
    path: Path
    lease: Lease | None = None

    def record(self) -> dict[str, str]:
        if self.lease:
            selected = self.lease.store.inspect()
            if selected.result != "selected" or selected.path != self.path:
                raise ValueError(f"selection changed: {self.path}")
        return {"path": str(self.path), "identity": self.asset.identity,
                "generation": self.lease.generation if self.lease else ""}

    @property
    def name(self) -> str:
        return "base.en" if self.asset.id == BASE.id else "small.en"


class Decoder:
    def __init__(self, peer: Peer, target: Target, config: AppConfig):
        self.peer = peer
        self.target = target
        self.config = config

    def transcribe(self, pcm: bytes, timeout: float) -> dict[str, Any]:
        whisper = self.config.whisper
        return self.peer.call("transcribe", pcm=pcm, beam=whisper.beam_size, suppress=True,
                              prompt=whisper.quality_initial_prompt or WHISPER_QUALITY_INITIAL_PROMPT,
                              timeout=timeout)

    def decode_pcm(self, pcm: bytes) -> str:
        return str(self.transcribe(pcm, 8)["text"])

    def provider(self) -> WhisperQualityRecognitionProvider:
        config = self.config
        return WhisperQualityRecognitionProvider(
            self, model_id=self.target.name, sample_rate=config.audio.sample_rate,
            channels=config.audio.channels, sample_width_bytes=config.audio.sample_width_bytes,
            beam_size=config.whisper.beam_size, initial_prompt=WHISPER_QUALITY_INITIAL_PROMPT,
            casing_lexicon=config.casing_lexicon, suppress_token_ids=(),
            device="cuda", compute_type="float16")


class Supervisor:
    """Serial transitions keep leases across release, candidate and possible rollback."""

    def __init__(self, exe: Path | None, version: str, config: AppConfig, emit: Callable[..., None],
                 lost: Callable[[Decoder], None],
                 peer_factory: Callable[[Path | None, str], Peer] = Peer):
        self.exe = exe
        self.version = version
        self.config = config
        self.emit = emit
        self.lost = lost
        self.peer_factory = peer_factory
        self.active: Decoder | None = None
        self.child: Decoder | None = None
        self.runtime: Lease | None = None
        self.leases: list[Lease] = []
        self.index = 0
        self.closing = threading.Event()
        self.generation = 0
        self.sample = Path(__file__).parents[1].joinpath("probe.pcm").read_bytes()
        if len(self.sample) != SIZE or hashlib.sha256(self.sample).hexdigest() != SHA256:
            raise ValueError("Invalid speech test recording")

    def release(self, deadline: float) -> None:
        self.active = None
        if self.child:
            decoder = self.child
            graceful = decoder.peer.stop(deadline)
            self.emit("decoder_stopped", pid=decoder.peer.proc.pid, model_id=decoder.target.name,
                      generation=self.generation, graceful=graceful, device="cuda", index=self.index,
                      compute_type="float16", level="info" if graceful else "warning",
                      reason="closed" if graceful else "forced_or_exited")
            self.child = None

    def close(self, deadline: float) -> None:
        self.release(deadline)
        for lease in self.leases:
            lease.close()
        self.leases.clear()
        self.runtime = None

    def _watch(self, decoder: Decoder) -> None:
        decoder.peer.proc.wait()
        if self.active is decoder and not self.closing.is_set():
            self.lost(decoder)

    def _test(self, target: Target, cancelled: Callable[[], bool]) -> None:
        if self.child or not self.runtime or self.closing.is_set() or cancelled():
            raise RuntimeError("Decoder unavailable or switch cancelled")
        runtime = Target(GPU_RUNTIME, self.runtime.path, self.runtime)
        args: dict[str, Any] = {"model_id": target.name, "index": self.index,
                "runtime": runtime.record(), "model": target.record()}
        peer = self.peer_factory(self.exe, self.version)
        decoder = self.child = Decoder(peer, target, self.config)
        self.generation += 1
        common = {"pid": peer.proc.pid, "model_id": target.name, "generation": self.generation,
                  "index": self.index, "device": "cuda", "compute_type": "float16"}
        self.emit("decoder_started", **common, selection=args)
        try:
            hello = peer.call("hello", timeout=6)
            loaded = peer.call("load", **args, timeout=45)
            if runtime.record() != args["runtime"] or target.record() != args["model"]:
                raise ValueError("Generation changed during decoder startup")
            result = decoder.transcribe(self.sample, 20)
            if words(result["text"]) != words(EXPECTED):
                raise ValueError(f"speech test mismatch: {result!r}")
            self.emit("gpu_decode_test", **common, result="passed", text=repr(result["text"]),
                      elapsed=result["elapsed"], load_seconds=loaded["elapsed"],
                      origins=result["origins"])
            if cancelled() or self.closing.is_set():
                raise RuntimeError("Switch cancelled")
        except Exception as exc:
            self.emit("gpu_decode_test", **common, result="failed", error=str(exc))
            self.release(time.monotonic() + 3)
            raise
        self.active = decoder
        self.emit("quality_switch", **common, decoder_pack_version=hello["decoder_pack_version"],
                  reason="small_passed" if target.asset == SMALL else "base_passed")
        threading.Thread(target=self._watch, args=(decoder,), daemon=True).start()

    def switch(self, target: Target, step: Callable[[str], None],
               cancelled: Callable[[], bool], disable: Callable[[], bool]) -> None:
        previous = self.active
        if cancelled():
            raise RuntimeError("Switch cancelled")
        if previous:
            step("Releasing Base")
            if cancelled():
                raise RuntimeError("Switch cancelled")
            self.release(time.monotonic() + 4)
        try:
            step("Testing Small" if target.asset == SMALL else "Testing Base")
            self._test(target, cancelled)
        except Exception as failure:
            if previous and not self.child and not self.closing.is_set() and not disable():
                step("Restoring Base")
                try:
                    self._test(previous.target, disable)
                except Exception as restore:
                    raise RuntimeError(f"{failure}. Base restoration failed: {restore}") from restore
            raise
