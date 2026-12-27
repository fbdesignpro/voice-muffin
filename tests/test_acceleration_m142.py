# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Private decoder and policy tests. Never download or load CUDA in the suite."""

from __future__ import annotations

import hashlib
import io
import struct
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from muffin_whisper import protocol
from muffin_whisper.client import Job
from muffin_whisper.probe import EXPECTED, SHA256, SIZE, words
from muffin_whisper.windows import activate
from voice_muffin.core.acceleration import (
    WHISPER_LICENSE,
    Offer,
    accepted,
    consent,
    permitted,
    selection,
)
from voice_muffin.core.config import Acceleration, load_candidate_settings, load_settings
from voice_muffin.core.model_catalog import BASE, GPU_RUNTIME, SMALL, validate_catalog
from voice_muffin.core.model_download import Downloads
from voice_muffin.core.model_http import Client, InterruptibleClient
from voice_muffin.core.model_paths import ModelLookupAttempt, ModelResolution
from voice_muffin.core.model_transfer import Stop
from voice_muffin.gui import acceleration
from voice_muffin.gui.model_config import ConfigChangedError, save_acceleration
from voice_muffin.recognition.gpu import Supervisor, Target


def test_reviewed_pair_and_new_install_size(tmp_path):
    plans = tuple(Downloads(tmp_path / "profile", tmp_path, asset,
                            free=lambda _: 10**10).plan() for asset in (GPU_RUNTIME, SMALL))
    # Exact pinned payloads are the upper bound offered before any HTTP request.
    assert [p.remaining_bytes for p in plans] == [572383685, 486098798]
    offer = Offer("automatic", plans)
    assert "1,058,482,483 bytes" in offer.describe()
    assert not offer.blocked and offer.covers(plans[0])
    assert not offer.covers(replace(plans[0], remaining_bytes=plans[0].remaining_bytes + 1))
    assert Offer("automatic", tuple(replace(p, available_bytes=max(
        x.required_bytes for x in plans)) for p in plans)).blocked
    assert not (tmp_path / "profile").exists()
    for archive in GPU_RUNTIME.archives:
        for changed in (replace(archive, disclosure=None),
                        replace(archive, tags=("py3", "none", "linux")),
                        replace(archive, file=replace(archive.file, sha256="5e6fc675" + "0"*56)),
                        replace(archive, members=archive.members[:-1])):
            with pytest.raises(ValueError):
                validate_catalog((replace(GPU_RUNTIME, archives=tuple(
                    changed if a == archive else a for a in GPU_RUNTIME.archives)),))


def test_cosmetic_and_host_changes_only_invalidate_transfer(tmp_path):
    first, second = GPU_RUNTIME.archives
    info = replace(first.disclosure, summary="Clarified wording")
    changed = replace(GPU_RUNTIME, archives=(replace(first, disclosure=info), second))
    assert changed.identity == GPU_RUNTIME.identity
    assert consent("automatic", changed) == consent("automatic")
    material = replace(changed, archives=(
        replace(first, disclosure=replace(info, terms_revision="next")), second))
    assert consent("automatic", material) != consent("automatic")
    assert consent("automatic") != consent("whisper-base")
    old = Downloads(tmp_path / "profile", tmp_path, SMALL).plan()
    file = SMALL.files[0]
    mirror = replace(file.sources[1], url="https://example.org/new-source")
    small = replace(SMALL, files=(replace(file, sources=(file.sources[0], mirror)), *SMALL.files[1:]))
    assert consent("automatic", small=small) == consent("automatic")
    assert not Offer("automatic", (old,)).covers(replace(old, asset=small))


@pytest.mark.parametrize("invalid", ["enabled=1", "enabled='true'", "accepted_offer='X'",
                                    "accepted_offer=1", "other=false"])
def test_malformed_overlay_rejected_as_a_whole(tmp_path, invalid):
    base, overlay = tmp_path / "base.toml", tmp_path / "settings.toml"
    base.write_bytes(b"")
    overlay.write_text("[whisper]\nbeam_size=8\n[acceleration]\n" + invalid)
    loaded = load_settings(base, overlay_path=overlay)
    assert loaded.state == "rejected"
    assert loaded.config == load_settings(base).config
    with pytest.raises((TypeError, ValueError)):
        load_candidate_settings(base, b"", overlay, overlay.read_bytes())
    with pytest.raises((TypeError, ValueError)):
        load_settings(overlay)


def test_consent_overlay_save_uses_fresh_snapshot_and_preserves_author_intent(tmp_path):
    base, overlay = tmp_path / "config/default.toml", tmp_path / "personal/settings.toml"
    base.parent.mkdir()
    base.write_bytes(b"")
    overlay.parent.mkdir()
    overlay.write_bytes(b"# personal\n[whisper]\ndevice='cpu'\n")
    snapshot = load_settings(base, overlay_path=overlay)
    assert snapshot.acceleration == Acceleration()
    resolution = ModelResolution(BASE.destination, "whisper", (
        ModelLookupAttempt("application", tmp_path / BASE.destination, "selected"),))
    with pytest.raises(ValueError, match="whisper.device"):
        selection(snapshot, resolution, tmp_path)
    digest = consent("automatic")
    saved = save_acceleration(snapshot, True, digest, data_root=overlay.parent)
    assert saved.config == snapshot.config and permitted(saved, "automatic")
    assert saved.overlay_bytes == overlay.read_bytes() and saved.overlay_bytes.startswith(b"# personal")
    disabled = save_acceleration(saved, False, digest, data_root=overlay.parent)
    assert not permitted(disabled, "automatic")
    overlay.write_bytes(b"# external edit")
    with pytest.raises(ConfigChangedError):
        save_acceleration(disabled, True, digest, data_root=overlay.parent)
    assert base.read_bytes() == b"" and overlay.read_bytes() == b"# external edit"


def test_probe_and_wire_exact_boundaries():
    sample = (Path(__file__).parents[1] / "src/voice_muffin/probe.pcm").read_bytes()
    assert len(sample) == SIZE and hashlib.sha256(sample).hexdigest() == SHA256
    assert words("…‘Don't’ … re-enter!") == ["don't", "re-enter"]
    assert words("abc") != words(EXPECTED)
    pipe = io.BytesIO()
    msg = {"op": "transcribe", "id": 1, "prompt": "Français", "suppress": True,
           "beam": 5, "pcm_bytes": len(sample)}
    protocol.send(pipe, msg, sample)
    protocol.send(pipe, {"id": 2, "closed": True})
    pipe.seek(0)
    assert protocol.read(pipe) == msg
    assert protocol.exact(pipe, len(sample)) == sample
    assert protocol.read(pipe) == {"id": 2, "closed": True}
    assert not pipe.read()
    for fields in ({"pcm_bytes": -2}, {"beam": True}, {"pcm_bytes": 3},
                   {"pcm_bytes": protocol.MAX_PCM+2}, {"extra": 0}):
        with pytest.raises(ValueError):
            protocol.request(msg | fields)
    for blob in (b"", struct.pack("<I", protocol.MAX_HEADER+1), b"\x08\0\0\0abc"):
        with pytest.raises((EOFError, ValueError)):
            protocol.read(io.BytesIO(blob))
    hello = {"id": 1, **protocol.hello("a")}
    for fields in ({"id": 2}, {"abi": "cp311"}, {"decoder_pack_version": "b"}, {"protocol": True}):
        with pytest.raises(ValueError):
            protocol.response(hello | fields, {"op": "hello", "id": 1}, "a", {})


@pytest.mark.parametrize("folder", ["_rocm_sdk_core", "_rocm_sdk_libraries_custom"])
def test_rocm_directory_refused_before_external_import(tmp_path, folder):
    (tmp_path / folder / "bin").mkdir(parents=True)
    with pytest.raises(ValueError, match="ROCm"):
        activate(tmp_path, tmp_path)


def test_cancel_stalled_connect_leaves_no_writer(monkeypatch):
    started, cancel, resume = threading.Event(), threading.Event(), threading.Event()

    def wait(*_args):
        started.set()
        resume.wait(3)
        return io.BytesIO()

    monkeypatch.setattr(Client, "get", wait)
    client = InterruptibleClient(cancel)
    result = []

    def connect():
        with pytest.raises(Stop, match="cancelled"):
            client.get("https://example.invalid")
        result.append("stopped")

    thread = threading.Thread(target=connect)
    thread.start()
    try:
        assert started.wait(1)
        cancel.set()
        thread.join(1)
        assert result == ["stopped"]
    finally:
        resume.set()


@pytest.mark.parametrize("restore_fails", [True, False])
def test_single_resident_model_and_small_rollback(tmp_path, monkeypatch, restore_fails):
    events = []
    resident = []
    config = load_settings().config

    class FakePeer:
        def __init__(self, *_args):
            assert not resident
            self.proc = SimpleNamespace(pid=123)
            resident.append(self)

        def call(self, op, **kwargs):
            if op == "load":
                events.append(kwargs["model_id"])
                if kwargs["model_id"] == "small.en" or (restore_fails and len(events) == 3):
                    raise RuntimeError("out of memory")
            return {"decoder_pack_version": "test", "text": EXPECTED, "origins": {}, "elapsed": 0.1}

        def stop(self, _deadline):
            assert resident.pop() is self
            return True

    gpu = Supervisor(tmp_path, "test", config, Mock(), Mock(), FakePeer)
    monkeypatch.setattr(gpu, "_watch", lambda _: None)
    monkeypatch.setattr(Target, "record", lambda _: {})
    gpu.runtime = SimpleNamespace(path=tmp_path)
    gpu.switch(Target(BASE, tmp_path), Mock(), lambda: False, lambda: False)
    with pytest.raises(RuntimeError, match="out of memory"):
        gpu.switch(Target(SMALL, tmp_path), Mock(), lambda: False, lambda: False)
    assert events == ["base.en", "small.en", "base.en"]
    assert (gpu.active is None) == restore_fails
    gpu.close(time.monotonic()+1)
    assert not resident


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows job objects")
def test_job_reaps_unresponsive_child():
    with subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"]) as child:
        try:
            job = Job(child)
            assert child.poll() is None
            job.close()
            child.wait(timeout=5)
        finally:
            if child.poll() is None:
                child.kill()


def test_startup_and_decline_do_not_save_or_request_bytes(tmp_path, monkeypatch):
    base, overlay = tmp_path / "config/default.toml", tmp_path / "personal/settings.toml"
    base.parent.mkdir()
    base.write_bytes(b"")
    overlay.parent.mkdir()
    snapshot = load_settings(base, overlay_path=overlay)
    model = ModelResolution(BASE.destination, "whisper", (
        ModelLookupAttempt("application", tmp_path / BASE.destination, "selected"),))
    events = []
    save = Mock()
    task = acceleration.AccelerationTask(tmp_path, overlay.parent, snapshot, model,
                                         events.append, save, nullcontext, Mock())
    task.supervisor = Supervisor(tmp_path, "test", snapshot.config, task.emit, Mock())
    monkeypatch.setattr(acceleration, "discover", lambda _: {
        "status": "eligible", "devices": [{"index": 0, "eligible": True}]})
    monkeypatch.setattr(acceleration, "check_tree", Mock())
    transfer = Mock(side_effect=AssertionError("unapproved transfer"))
    monkeypatch.setattr(Downloads, "fetch", transfer)
    task.start("startup", lambda run: run())
    assert events[-1].phase == "idle" and task.scope == "automatic"
    task.start("review", lambda run: run())
    assert events[-1].phase == "offer"
    assert [p.asset for p in events[-1].offer.plans] == [GPU_RUNTIME, SMALL]
    assert not overlay.exists()
    save.assert_not_called()
    task.settings = save_acceleration(snapshot, True, consent(task.scope), data_root=overlay.parent)
    task.start("startup", lambda run: run())
    # A model still to download is a normal state, so the note reads as one.
    assert events[-1].text == ("The GPU runtime is not installed. "
                               "Choose Retry to download it.")
    assert "Error" not in events[-1].text and events[-1].phase == "idle"
    transfer.assert_not_called()
    save.assert_not_called()


def test_offer_view_says_what_is_needed_in_megabytes(tmp_path):
    from voice_muffin.gui.acceleration_panel import gigabytes, offer_view

    profile = tmp_path / "profile"
    plans = tuple(Downloads(profile, tmp_path, asset,
                            free=lambda _: 10**10).plan() for asset in (GPU_RUNTIME, SMALL))
    first = offer_view(Offer("automatic", plans))
    # 572,383,685 and 486,098,798 bytes, to the nearest decimal megabyte.
    assert [c.size for c in first.components] == ["572 MB", "486 MB"]
    assert "Accept" in first.accept and not first.warning
    assert [c.location for c in first.components] == [str(profile / "runtimes"),
                                                      str(profile / "models")]
    for component, plan in zip(first.components, plans, strict=True):
        assert gigabytes(plan.required_bytes) in component.space
    assert all(a.disclosure.terms_url in first.terms for a in GPU_RUNTIME.archives if a.disclosure)
    assert WHISPER_LICENSE in first.terms
    # Space needs round up and free space rounds down, so neither is overstated in our favor.
    assert (gigabytes(1_400_000_001), gigabytes(1_499_999_999, floor=True)) == ("1.5 GB", "1.4 GB")
    # Terms accepted before: only the transfer is approved, with no license panel.
    again = offer_view(Offer("automatic", plans, terms=False))
    assert again.components == first.components and not again.terms
    assert "Accept" not in again.accept
    present = tuple(replace(p, result="installed", remaining_bytes=0, required_bytes=0)
                    for p in plans)
    agreement = offer_view(Offer("automatic", present))
    assert not agreement.components and agreement.notes and agreement.terms
    assert "Accept" in agreement.accept
    full = offer_view(Offer("automatic", tuple(replace(p, available_bytes=1) for p in plans)))
    assert "0.0 GB available" in full.warning


def test_accepted_terms_are_not_asked_again_and_turning_off_keeps_them(tmp_path, monkeypatch):
    base, overlay = tmp_path / "config/default.toml", tmp_path / "personal/settings.toml"
    base.parent.mkdir()
    base.write_bytes(b"")
    overlay.parent.mkdir()
    # Accepted once, then turned off.
    settings = save_acceleration(load_settings(base, overlay_path=overlay), False,
                                 consent("automatic"), data_root=overlay.parent)
    model = ModelResolution(BASE.destination, "whisper", (
        ModelLookupAttempt("application", tmp_path / BASE.destination, "selected"),))
    events, saves = [], []

    def save(enabled, digest):
        saves.append((enabled, digest))
        return save_acceleration(task.settings, enabled, digest, data_root=overlay.parent)

    task = acceleration.AccelerationTask(tmp_path, overlay.parent, settings, model,
                                         events.append, save, nullcontext, Mock())
    task.supervisor = Supervisor(None, "test", settings.config, task.emit, Mock())
    monkeypatch.setattr(acceleration, "discover", lambda _: {
        "status": "eligible", "devices": [{"index": 0, "eligible": True}]})
    monkeypatch.setattr(acceleration, "check_tree", Mock())
    monkeypatch.setattr(Downloads, "fetch", Mock(side_effect=AssertionError("unapproved transfer")))
    task.start("review", lambda run: run())
    assert events[-1].phase == "offer" and not events[-1].offer.terms and not saves

    # Nothing to fetch: straight to the switch, with no dialog at all.
    monkeypatch.setattr(Downloads, "plan", lambda self, **_: SimpleNamespace(
        result="installed", offending_path=None))
    task._acquire = lambda svc, approval, plan: SimpleNamespace(path=tmp_path / svc.asset.id)
    task._switch = lambda target: setattr(task.supervisor, "active", SimpleNamespace(target=target))
    seen = len(events)
    task.start("review", lambda run: run())
    assert events[-1].phase == "active" and events[-1].active == "small.en"
    assert not any(e.offer for e in events[seen:])
    assert saves == [(True, consent("automatic"))] and permitted(task.settings, "automatic")

    task.supervisor.close = Mock()
    task.start("disable", lambda run: run())
    stored = load_settings(base, overlay_path=overlay)
    assert not stored.acceleration.enabled and accepted(stored, "automatic")
    # Turning off after the terms changed must not accept the newer terms.
    task.settings = save_acceleration(stored, True, "0" * 64, data_root=overlay.parent)
    task.start("disable", lambda run: run())
    assert load_settings(base, overlay_path=overlay).acceleration.accepted_offer == "0" * 64


@pytest.mark.parametrize("small_works", [True, False])
def test_startup_loads_local_small_directly_and_falls_back_to_base(tmp_path, monkeypatch,
                                                                    small_works):
    base, overlay = tmp_path / "config/default.toml", tmp_path / "personal/settings.toml"
    base.parent.mkdir()
    base.write_bytes(b"")
    overlay.parent.mkdir()
    settings = save_acceleration(load_settings(base, overlay_path=overlay), True,
                                 consent("automatic"), data_root=overlay.parent)
    model = ModelResolution(BASE.destination, "whisper", (
        ModelLookupAttempt("application", tmp_path / BASE.destination, "selected"),))
    events = []
    task = acceleration.AccelerationTask(tmp_path, overlay.parent, settings, model,
                                         events.append, Mock(), nullcontext, Mock())
    task.supervisor = Supervisor(None, "test", settings.config, task.emit, Mock())
    monkeypatch.setattr(acceleration, "discover", lambda _: {
        "status": "eligible", "devices": [{"index": 0, "eligible": True}]})
    monkeypatch.setattr(acceleration, "check_tree", Mock())
    monkeypatch.setattr(Downloads, "plan", lambda self, **_: SimpleNamespace(
        result="installed", offending_path=None))
    task._acquire = lambda svc, approval, plan: SimpleNamespace(path=tmp_path / svc.asset.id)
    tested = []

    def switch(target):
        tested.append(target.asset.id)
        if target.asset == SMALL and not small_works:
            raise RuntimeError("out of memory")
        task.supervisor.active = SimpleNamespace(target=target)

    task._switch = switch
    task.start("startup", lambda run: run())
    if small_works:
        # No Base load to throw away: one switch, straight to Small.
        assert tested == [SMALL.id] and events[-1].phase == "active"
        assert events[-1].active == "small.en"
    else:
        assert tested == [SMALL.id, BASE.id] and events[-1].active == "base.en"
        assert "out of memory" in events[-1].text and events[-1].phase == "idle"


def test_pending_damage_requires_new_transfer_approval(tmp_path, monkeypatch):
    settings = load_settings()
    task = acceleration.AccelerationTask(tmp_path, tmp_path, settings, None,
                                         Mock(), Mock(), nullcontext, Mock())
    svc = Downloads(tmp_path, tmp_path, GPU_RUNTIME)
    pending = SimpleNamespace(result="verification_pending", path=tmp_path, lease=None,
                              error="mismatched SHA-256")
    monkeypatch.setattr(svc.store, "inspect", lambda **kw: pending)
    old = Offer("automatic", (svc.plan(),))
    repair = task._plan(svc)
    assert repair.local.result == "corrupt" and repair.enabled
    assert len(repair.local.inputs) == len(GPU_RUNTIME.inputs)
    assert not old.covers(repair)
    assert Offer("automatic", (repair,)).covers(repair)
    with pytest.raises(acceleration.ExpectedStop, match="Choose Retry"):
        task._acquire(svc, old, repair)
    # A cancelled transfer is reported without an exception name, unlike a real fault.
    monkeypatch.setattr(svc, "fetch", lambda **kw: SimpleNamespace(
        lease=None, result="cancelled", detail=""))
    with pytest.raises(acceleration.ExpectedStop, match="cancelled"):
        task._acquire(svc, Offer("automatic", (repair,)), repair)
    for error, shown in ((acceleration.ExpectedStop("Stopped."), "Stopped."),
                         (OSError("disk"), "OSError: disk")):
        task._prepare = Mock(side_effect=error)
        task.start("review", lambda run: run())
        assert task.post.call_args.args[0].text == shown


@pytest.mark.parametrize(("enabled", "results", "expected"), [
    (False, ("ready", "ready"), "GPU-enhanced recognition is off."),
    (True, ("installed", "ready"),
     "Whisper Small is not installed. Choose Retry to download it."),
    (True, ("ready", "insufficient_space"),
     "The GPU runtime and Whisper Small are not installed. Choose Retry to download them."),
    (True, ("installed", "installed"),
     "License terms not accepted. Choose Retry to review them again."),
])
def test_a_declined_offer_names_what_is_still_missing(enabled, results, expected):
    from voice_muffin.gui.acceleration_panel import declined_note

    offer = SimpleNamespace(plans=[SimpleNamespace(asset=asset, result=result)
                                   for asset, result in zip((GPU_RUNTIME, SMALL), results, strict=True)])
    assert declined_note(SimpleNamespace(enabled=enabled, offer=offer)) == expected


def test_modal_waits_for_gui_before_resuming(tmp_path):
    messages = []
    posted = threading.Event()

    def post(msg):
        messages.append(msg)
        posted.set()

    task = acceleration.AccelerationTask(tmp_path, tmp_path, load_settings(), None,
                                         post, Mock(), nullcontext, Mock())
    worker = threading.Thread(target=task.modal, args=("Resuming recognition", "resume"))
    worker.start()
    assert posted.wait(1) and worker.is_alive()
    messages[0].rendered.set()
    worker.join(1)
    assert not worker.is_alive()


def test_decoder_uses_actual_compute_type_and_device():
    from muffin_whisper.__main__ import backend

    model = SimpleNamespace(device="cuda", device_index=[1], compute_type="float16",
                            model_is_loaded=True)
    wrapper = SimpleNamespace(model=model)
    assert backend(wrapper, "small.en", 1)["index"] == 1
    for key, value in (("device", "cpu"), ("device_index", [0]),
                       ("compute_type", "float32"), ("model_is_loaded", False)):
        previous = getattr(model, key)
        setattr(model, key, value)
        with pytest.raises(RuntimeError, match="incorrect backend"):
            backend(wrapper, "base.en", 1)
        setattr(model, key, previous)


def test_audio_pause_finishes_current_speech_and_discards_following_chunks():
    from voice_muffin.audio.endpointing import EndpointDetector
    from voice_muffin.core.events import AudioChunk, SpeechEnd, SpeechStart
    from voice_muffin.runtime.session import _AudioEndpointSource

    source = _AudioEndpointSource(load_settings().config)
    vad = Mock()
    vad.is_speech.side_effect = [True, False]
    detector = source.detector = EndpointDetector(min_speech_ms=20, end_silence_ms=20, vad=vad)
    source.capture = Mock()
    chunks = iter(AudioChunk(bytes(detector.bytes_per_frame), detector.format, i * 0.02, i)
                  for i in range(5))

    def read(timeout):
        chunk = next(chunks, None)
        if chunk is None:
            source.stop()
        return chunk

    source.capture.read_chunk.side_effect = read
    source.start()
    events = iter(source)
    assert isinstance(next(events), SpeechStart)
    source.pause.set()
    rest = list(events)
    assert isinstance(rest[-1], SpeechEnd)
    assert source.paused.is_set()
    # Chunks arriving after the endpoint must never reach VAD or the next pre-roll.
    assert vad.is_speech.call_count == 2


def test_cpu_and_pipe_transcripts_follow_the_same_application_mapping(
    monkeypatch: pytest.MonkeyPatch,
):
    from voice_muffin.recognition.quality_whisper import WhisperQualityRecognitionSession

    # CI's pure-Python job has no numpy; this test covers text mapping, not PCM conversion.
    monkeypatch.setattr(
        "voice_muffin.recognition.quality_whisper._pcm_s16le_to_float32",
        lambda pcm: tuple(pcm),
    )
    raw = " Hello, World!"
    settings = load_settings()
    cpu = SimpleNamespace(transcribe=lambda *_a, **_kw: (
        iter([SimpleNamespace(text=" Hello,"), SimpleNamespace(text=" World!")]), None))
    decoder = SimpleNamespace(decode_pcm=Mock(return_value=raw))
    results = []
    for provider in (cpu, decoder):
        session = WhisperQualityRecognitionSession("u", provider, {}, settings.config.casing_lexicon)
        session.accept_audio(bytes(640))
        results.append(session.finish())
    assert results[0] == results[1]
    assert results[0].text_trace.raw_text == raw
    decoder.decode_pcm.assert_called_once_with(bytes(640))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows generation reader")
def test_decoder_reader_independently_blocks_retirement(tmp_path):
    import json
    from contextlib import ExitStack

    from muffin_whisper.windows import retain
    from voice_muffin.core.model_locks import Busy, Lock

    generation = "1" * 32
    version = tmp_path / "versions" / generation
    state = tmp_path / "state" / generation
    version.mkdir(parents=True)
    state.mkdir(parents=True)
    lock = state / "reader.lock"
    lock.touch()
    marker = {"generation": generation, "identity": GPU_RUNTIME.identity}
    (tmp_path / "active.json").write_text(json.dumps(marker))
    (state / "verified.json").write_text(json.dumps(dict(**marker, files={})))
    with ExitStack() as locks:
        assert retain(dict(**marker, path=str(version)), locks, managed=True) == version
        with pytest.raises(Busy):
            Lock(lock, exclusive=True)
    with Lock(lock, exclusive=True):
        pass


@pytest.mark.parametrize("automatic", [True, False])
def test_decoder_exit_only_changes_future_admissions(automatic):
    from tests.test_quality_manager import FakeProvider, quality_manager, utterance
    from voice_muffin.core.events import SpeechStart

    gpu = FakeProvider(device="cuda", compute_type="float16")
    cpu = FakeProvider(device="cpu", compute_type="int8") if automatic else None
    manager = quality_manager(gpu)
    manager.start()
    try:
        before = manager.begin_utterance(SpeechStart("before", time.monotonic(), 0))
        manager.retire_failed_decoder(cpu)
        assert before.provider_info == gpu.info
        event, frames = utterance("after", (bytes(320),))
        after = manager.begin_utterance(SpeechStart("after", event.started_at_monotonic, 0))
        assert after.provider_info == (cpu.info if cpu else None)
        if cpu:
            assert manager.accept_frame(frames[0])
            assert manager.finalize_utterance(event) is after
            result = manager.select_plain_payload("after", "fast")
            assert result.device == "cpu" and result.compute_type == "int8"
            assert [call[0] for call in cpu.starts] == ["after"]
        else:
            assert not manager.diagnostics().eager_permitted
    finally:
        assert manager.stop(time.monotonic() + 2)
    assert gpu.close_count == 1
    if cpu:
        assert cpu.close_count == 1


def test_wrong_native_origin_is_rejected(tmp_path, monkeypatch):
    from muffin_whisper import windows

    monkeypatch.setattr(windows, "module_path", lambda name: tmp_path / "wrong" / name)
    with pytest.raises(RuntimeError, match="ctranslate2.dll"):
        windows.origins(tmp_path / "verified", tmp_path / "private")


def test_unconfirmed_exit_prevents_small_and_restoration(tmp_path):
    factory = Mock()
    gpu = Supervisor(tmp_path, "test", load_settings().config, Mock(), Mock(), factory)
    peer = Mock()
    peer.stop.side_effect = TimeoutError("process still alive")
    gpu.child = gpu.active = SimpleNamespace(peer=peer, target=Target(BASE, tmp_path))
    with pytest.raises(TimeoutError, match="still alive"):
        gpu.switch(Target(SMALL, tmp_path), Mock(), lambda: False, lambda: False)
    assert gpu.active is None and gpu.child is not None
    factory.assert_not_called()


def test_source_checkout_starts_the_decoder_module_in_one_process(tmp_path, monkeypatch):
    from muffin_whisper import client

    # A venv's python.exe would add a second process, whose PID replies cannot report.
    launcher, base = tmp_path / "venv/Scripts/python.exe", tmp_path / "Python312/python.exe"
    monkeypatch.setattr(client.sys, "executable", str(launcher))
    monkeypatch.setattr(client.sys, "_base_executable", str(base), raising=False)
    args, cwd, env = client.command(None, "--stdio")
    assert args == [str(base), "-I", "-B", "-m", "muffin_whisper", "--stdio"]
    assert cwd == base.parent and env["__PYVENV_LAUNCHER__"] == str(launcher) and env["PATH"] == ""
    exe = tmp_path / "decoder/VoiceMuffinGPU.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"")
    args, cwd, env = client.command(exe, "--devices")
    assert args == [str(exe.resolve()), "--devices"] and cwd == exe.resolve().parent
    assert "__PYVENV_LAUNCHER__" not in env


def test_decoder_program_is_the_frozen_one_only_in_packaged_builds(tmp_path, monkeypatch):
    from voice_muffin.recognition.gpu import decoder_program

    monkeypatch.delattr(sys, "frozen", raising=False)
    assert decoder_program(tmp_path) == (None, protocol.SOURCE_VERSION)
    (tmp_path / "BUILD-INFO.json").write_bytes(b'{"pack_version": "1.2.3"}')
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert decoder_program(tmp_path) == (tmp_path / "decoder/VoiceMuffinGPU.exe", "1.2.3")


def test_source_decoder_proves_only_the_downloaded_runtime(tmp_path, monkeypatch):
    from muffin_whisper import windows

    runtime, private = tmp_path / "runtime", tmp_path / "private"
    loaded = windows.native(runtime) | {n: private / n for n in (*protocol.CRT, "python312.dll")}
    monkeypatch.setattr(windows, "module_path", loaded.get)
    for name in [n for n in sys.modules if n.split(".")[0] == "ctranslate2"]:
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(
            __file__=str(runtime / "ctranslate2/__init__.py")))
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(
        __file__=str(tmp_path / "venv/numpy/__init__.py")))
    found = windows.origins(runtime, None)
    assert set(windows.native(runtime)) <= found.keys() and "python312.dll" not in found
    # The frozen decoder still requires its own bundle for everything else.
    with pytest.raises(RuntimeError, match="unexpected Python module"):
        windows.origins(runtime, private)
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(
        __file__=str(tmp_path / "venv/ctranslate2/__init__.py")))
    with pytest.raises(RuntimeError, match="unexpected Python module ctranslate2"):
        windows.origins(runtime, None)


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows job objects")
def test_source_decoder_answers_hello_and_closes():
    from muffin_whisper.client import Peer

    peer = Peer(None, protocol.SOURCE_VERSION)
    try:
        assert peer.call("hello", timeout=30)["decoder_pack_version"] == protocol.SOURCE_VERSION
    finally:
        assert peer.stop(time.monotonic() + 10)


def test_gui_decoder_owns_forced_cuda_and_other_callers_load_in_process(tmp_path, monkeypatch):
    from voice_muffin.runtime import bootstrap

    config = load_settings().config
    config = replace(
        config,
        models=replace(config.models, quality_model=BASE.id),
        recognition=replace(config.recognition,
                            quality=replace(config.recognition.quality, enabled=True)),
        whisper=replace(config.whisper, device="cuda", compute_type="float16"))
    tree = ModelResolution(BASE.destination, "whisper", (
        ModelLookupAttempt("application", tmp_path, "selected"),))
    selection = bootstrap.ModelSelection(immediate=tree, quality=tree)
    load = Mock(return_value="in-process")
    monkeypatch.setitem(bootstrap._QUALITY_PROVIDER_REGISTRATIONS, "whisper",
                        bootstrap._QualityProviderRegistration(load, Mock()))
    monkeypatch.delattr(sys, "frozen", raising=False)
    model, detail = bootstrap._load_quality_model(config, object(), selection,
                                                  cuda_through_decoder=True)
    assert model is None and detail and "acceleration" in detail
    load.assert_not_called()
    assert bootstrap._load_quality_model(config, object(), selection) == ("in-process", None)
