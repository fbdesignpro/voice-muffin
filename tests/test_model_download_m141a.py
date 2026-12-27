# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tiny local M141A inventories. Every network response is supplied by the test."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import shutil
import ssl
import subprocess
import sys
import zipfile
from dataclasses import replace
from email.utils import formatdate
from pathlib import Path

import pytest

from voice_muffin.core import data_lock, model_catalog, model_integrity, model_paths, model_store
from voice_muffin.core.model_catalog import (
    BASE,
    SMALL,
    SMALL_DEFAULT,
    VOSK,
    Archive,
    Asset,
    File,
    Member,
    Source,
    small_sources,
    validate_catalog,
)
from voice_muffin.core.model_download import Downloads
from voice_muffin.core.model_http import Client
from voice_muffin.core.model_paths import ModelSearchRoots, resolve_model
from voice_muffin.core.model_store import Store
from voice_muffin.devtools import model_mirror
from voice_muffin.runtime.bootstrap import _repin

BODY = b"0123456789" * 8


def pin(name, data=BODY):
    return File(name, len(data), hashlib.sha256(data).hexdigest())


def small(count=1):
    return replace(SMALL, files=tuple(replace(pin(f.name), sources=f.sources)
                                      for f in SMALL.files[:count]))


class Reply(io.BytesIO):
    def __init__(self, data=BODY, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data)), **headers}
        self.redirects = []
        self.host_name = "test"


class Responses:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def get(self, url, offset=0, validator=""):
        self.requests.append((url, offset, validator))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def profile(tmp_path):
    root = tmp_path / "profile"
    yield root
    data_lock.release(root)


@pytest.fixture
def manual(tmp_path):
    path = tmp_path / "manual"
    path.mkdir()
    for file in SMALL.files:
        (path / file.name).write_bytes(BODY)
    return path


def service(profile, client=None, *, asset=None, **kwargs):
    return Downloads(profile, profile.parent / "app", asset or small(),
                     client=client or Responses(), **kwargs)


@pytest.mark.parametrize("bad", ["../a", "/a", "D:relative", "a:b", "a//b", "a\\b", "NUL.txt",
                                 "a/./b", "a/b ", "a/b.", "COM1", "a\x00b"])
def test_portable_names_and_source_policy(bad):
    with pytest.raises(ValueError):
        validate_catalog((replace(BASE, files=(pin(bad),)),))


def test_catalog_constraints():
    for asset in (
        replace(BASE, files=(pin("A"), pin("a"))),
        replace(BASE, files=(replace(pin("x"), size=0),)),
        replace(BASE, files=(replace(pin("x"), sha256="X" * 64),)),
        replace(BASE, files=SMALL.files),
        replace(SMALL, files=(replace(SMALL.files[0], sources=SMALL.files[0].sources[::-1]),)),
        replace(SMALL, revision="main"),
        replace(SMALL, files=(replace(pin("x"), sources=small_sources(SMALL, "x", True)),)),
    ):
        with pytest.raises(ValueError):
            validate_catalog((asset,))
    with pytest.raises(ValueError):
        validate_catalog((BASE, replace(SMALL, destination=BASE.destination.upper())))
    assert small().identity != replace(small(), files=small(2).files).identity


def test_offline_repair_cache_and_rollback(profile, manual, monkeypatch):
    asset = small(4)
    monkeypatch.setattr(model_paths, "SMALL", asset)
    events = []
    svc = service(profile, asset=asset, emit=events.append)
    initial = svc.install(manual).lease
    assert initial and initial.path != manual
    assert events[0]["hashed_bytes"] == 4 * len(BODY)
    roots = ModelSearchRoots(profile.parent / "app", profile)
    chosen = resolve_model(SMALL_DEFAULT, "whisper", roots, use=True)
    assert chosen.path == initial.path and chosen.lease
    assert not resolve_model(str(initial.path), "whisper", roots).available
    assert not resolve_model(str(svc.store.stage), "whisper", roots).available
    cache = svc.store.root / "state" / initial.generation / "verified.json"
    with monkeypatch.context() as patch:
        patch.setattr(model_integrity, "digest", lambda p: pytest.fail("cache hit read payload"))
        assert svc.plan().result == "installed"
        hit = Store(profile, asset, events.append).inspect(use=True)
        assert hit.lease and hit.path == initial.path
        hit.lease.close()
        assert events[-1]["result"] == "cache_hit" and not events[-1]["hashed_bytes"]
    cache.write_bytes(b"!")
    assert svc.plan().result == "verification_pending" and cache.read_bytes() == b"!"
    assert not resolve_model(SMALL_DEFAULT, "whisper", roots).available
    assert initial.recheck().lease
    assert events[-1]["result"] == "reverified"
    newer = svc.install(manual).lease
    assert newer and newer.path != initial.path
    assert _repin(chosen).path == initial.path
    initial.close()
    assert chosen.path.exists()
    (chosen.path / "model.bin").write_bytes(b"x" * len(BODY))
    cache.unlink()
    assert not _repin(chosen).available
    chosen.lease.close()
    assert not chosen.path.exists() and not cache.parent.exists()
    assert manual.exists() and newer.path.exists()
    newer.close()


def test_flat_default_and_custom_never_redirect_writes(profile, manual, monkeypatch):
    asset = small(4)
    monkeypatch.setattr(model_paths, "SMALL", asset)
    app = profile.parent / "app"
    flat = profile / SMALL_DEFAULT
    flat.parent.mkdir(parents=True)
    # A Windows scanner may still have a file open in the freshly seeded tree.
    shutil.copytree(manual, flat)
    svc = service(profile, asset=asset)
    assert svc.plan().result == "reusable"
    for custom in (str(flat), "models/other"):
        custom_svc = service(profile, asset=asset, configured=custom)
        local = custom_svc.inspect()
        assert local.result == "custom_path" and local.flat.configured == custom
        assert not custom_svc.plan().enabled and not custom_svc.plan().remaining_bytes
        assert custom_svc.plan().result == ("reusable" if custom == str(flat) else "custom_path")
        assert not custom_svc.install(flat).lease
    (flat / "config.json").write_bytes(b"!")
    assert svc.plan().enabled and svc.inspect().pin_error
    marker = svc.store.marker
    marker.parent.mkdir(parents=True)
    roots = ModelSearchRoots(app, profile)
    for malformed in ("{", '{"generation":".."}', '{"generation":"a","identity":"bad"}'):
        marker.write_text(malformed)
        resolution = resolve_model(SMALL_DEFAULT, "whisper", roots)
        assert resolution.path == flat
        assert resolution.attempts[0].path == marker
        assert resolution.attempts[0].result == "incomplete"
    assert resolve_model(str(flat), "whisper", roots).path == flat


def test_space_and_lock_refuse_before_request(profile):
    client = Responses()
    svc = service(profile, client)
    peak = svc.plan().required_bytes
    assert not profile.exists()
    svc.free = lambda p: peak - 1
    outcome = svc.fetch()
    assert outcome.result == "insufficient_space"
    assert outcome.detail["required_bytes"] == peak and not profile.exists()
    svc.free = lambda p: peak
    assert svc.plan().enabled
    with svc.store.writer():
        assert svc.fetch().result == "lock_conflict"
    assert not svc.store.stage.exists() and not client.requests


@pytest.mark.skipif(sys.platform != "win32", reason="launch build path limit")
def test_windows_path_limit(profile):
    long = profile / ("x" * 180)
    svc = service(long)
    assert svc.plan().result == "path_too_long"
    assert not long.exists()


def test_publication_failure_and_cancellation(profile, manual, monkeypatch):
    svc = service(profile, asset=small(4))
    prior = svc.install(manual).lease
    marker = svc.store.marker
    old = marker.read_bytes()
    original = model_store.file_replace.replace_file
    attempts = []

    def denied(src, dst):
        if dst == marker:
            attempts.append(dst)
            error = PermissionError("sharing")
            error.winerror = 32
            raise error
        original(src, dst)

    monkeypatch.setattr(model_store.file_replace, "replace_file", denied)
    assert svc.install(manual).result == "permission_denied"
    assert len(attempts) == 3 and marker.read_bytes() == old
    svc.cancelled = lambda: True
    assert svc.install(manual).result == "cancelled" and marker.read_bytes() == old

    def after(src, dst):
        original(src, dst)
        if dst == marker:
            svc.cancelled = lambda: True

    svc.cancelled = lambda: False
    monkeypatch.setattr(model_store.file_replace, "replace_file", after)
    new = svc.install(manual)
    assert new.lease and marker.read_bytes() != old
    prior.close()
    new.lease.close()


@pytest.mark.parametrize("kind", ["reader", "writer"])
def test_process_death_releases_locks(profile, manual, kind):
    svc = service(profile, asset=small(4))
    first = svc.install(manual).lease
    path = first.path
    lock = (svc.store.control / "writer.lock" if kind == "writer" else
            svc.store.root / "state" / first.generation / "reader.lock")
    code = """
import sys
from pathlib import Path
from voice_muffin.core.model_locks import Lock
with Lock(Path(sys.argv[1]), exclusive=sys.argv[2] == 'writer'):
    print('locked', flush=True)
    sys.stdin.readline()
"""
    with subprocess.Popen([sys.executable, "-c", code, str(lock), kind],
                          stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True) as child:
        try:
            assert child.stdout.readline().strip() == "locked"
            next_set = svc.install(manual)
            if kind == "writer":
                assert next_set.result == "lock_conflict"
            else:
                assert next_set.lease
                next_set.lease.close()
            first.close()
            assert path.is_dir()
        finally:
            child.kill()
    reopened = svc.store.inspect(use=True)
    assert reopened.lease and path.exists() == (kind == "writer")
    reopened.lease.close()


@pytest.mark.parametrize("response", [401, 403, 404, 410, ssl.SSLError("tls")])
def test_immediate_fallback(profile, response):
    primary = Reply(status=response) if isinstance(response, int) else response
    client = Responses(primary, Reply())
    result = service(profile, client).fetch()
    assert result.lease
    assert [r[0] for r in client.requests] == [s.url for s in small().files[0].sources]
    result.lease.close()


@pytest.mark.parametrize("header,delay", [("20", 20), (formatdate(130, usegmt=True), 30),
                                          ("bad", 60), (None, 60)])
def test_cooldown_across_restarts(profile, header, delay):
    client = Responses(Reply(status=429, **{"Retry-After": header}), Reply(status=404))
    failed = service(profile, client, clock=lambda: 100).fetch()
    assert failed.detail["retry_at"] == 100 + delay
    second = Responses(Reply(status=404))
    assert service(profile, second, clock=lambda: 101).fetch().result == "retry_available"
    assert len(second.requests) == 1 and "github.com" in second.requests[0][0]
    third = Responses(Reply())
    installed = service(profile, third, clock=lambda: 101 + delay).fetch()
    assert installed.lease and "huggingface.co" in third.requests[0][0]
    installed.lease.close()


def test_retry_backoff_exhaustion_and_skip(profile):
    waits = []
    client = Responses(Reply(), TimeoutError(), ConnectionRefusedError(), Reply(status=500),
                       Reply(b"X" * len(BODY)))
    svc = service(profile, client, asset=small(3), sleep=waits.append)
    assert svc.fetch().result == "retry_available"
    assert sum(waits) == pytest.approx(3)
    assert len(client.requests) == 5
    assert all("tokenizer" in u for u, *_ in client.requests[1:])
    client.answers.extend((Reply(), Reply()))
    outcome = svc.fetch()
    assert outcome.lease and len(client.requests) == 7
    outcome.lease.close()


@pytest.mark.parametrize("case", ["ok", "weak", "absent", "corrupt", "ignored", "416", "bad_range",
                                  "bad_etag", "bad_body"])
def test_resume_final_validator_and_prefix(profile, case):
    validator = {"weak": 'W/"v"', "absent": None}.get(case, '"v"')
    client = Responses(Reply(BODY[:8], ETag=validator, **{"Content-Length": str(len(BODY))}))
    svc = service(profile, client)
    svc.sleep = lambda _: setattr(svc, "cancelled", lambda: True)
    assert svc.fetch().result == "cancelled"
    if case == "corrupt":
        (svc.store.stage / "0.part").write_bytes(b"abcdefgh")
    svc = service(profile, client)
    if case in ("bad_range", "bad_etag", "bad_body", "ok"):
        reply = Reply(b"!" * 72 if case == "bad_body" else BODY[8:], 206,
                      ETag='"x"' if case == "bad_etag" else '"v"',
                      **{"Content-Range": "bad" if case == "bad_range" else "bytes 8-79/80"})
        client.answers.append(reply)
    if case == "416":
        client.answers.append(Reply(status=416))
    client.answers.append(Reply())
    result = svc.fetch()
    assert result.lease
    if case in ("weak", "absent", "corrupt"):
        assert client.requests[1][1:] == (0, "")
    else:
        assert client.requests[1][1:] == (8, '"v"')
    if case in ("416", "bad_etag", "bad_range", "bad_body"):
        assert client.requests[2][1:] == (0, "")
        assert ("github.com" in client.requests[2][0]) == (case == "bad_body")
    result.lease.close()


def test_disk_full_does_not_fall_back(profile, monkeypatch):
    client = Responses(Reply())
    svc = service(profile, client)

    def full(_fd):
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(os, "fsync", full)
    assert svc.fetch().result == "disk_full"
    assert len(client.requests) == 1 and not svc.store.marker.exists()


def wheel_pair(*, unsafe=False, corrupt=False):
    archives = []
    responses = []
    for name in ("engine", "cublas"):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as package:
            package.writestr("lib/dll", BODY)
            package.writestr("../escape" if unsafe and name == "cublas" else "METADATA", b"text")
        data = output.getvalue()
        filename = f"{name}-1-py3-none-win_amd64.whl"
        source = Source("pypi", f"https://files.pythonhosted.org/packages/{filename}")
        member = pin(f"bin/{name}.dll", b"!" * len(BODY) if corrupt and name == "cublas" else BODY)
        archives.append(Archive("1", replace(pin(filename, data), sources=(source,)),
                                (Member("lib/dll", member),), ("py3", "none", "win_amd64"),
                                model_catalog.GPU_RUNTIME.archives[len(archives)].disclosure))
        responses.append(Reply(data))
    asset = Asset("gpu-runtime", "runtime", "test", "https://pypi.org/", "1", "test",
                  " ".join(a.disclosure.attribution for a in archives), "pypi", "runtimes/.managed/gpu",
                  tuple(a.members[0].installed for a in archives), tuple(archives))
    return asset, Responses(*responses)


@pytest.mark.parametrize("failure", ["unsafe", "digest", "disk"])
def test_wheel_pair_and_second_extraction_failure(profile, failure, monkeypatch):
    pair, client = wheel_pair()
    monkeypatch.setattr(model_catalog, "GPU_RUNTIME", pair)
    svc = service(profile, client, asset=pair)
    first = svc.fetch()
    assert first.lease
    first.lease.close()
    assert svc.store.inspect().result == "selected"
    assert all(url.startswith("https://files.pythonhosted.org/") for url, *_ in client.requests)
    assert sorted(p.name for p in (first.lease.path / "bin").iterdir()) == ["cublas.dll", "engine.dll"]
    bad, client = wheel_pair(unsafe=failure == "unsafe", corrupt=failure == "digest")
    if failure == "disk":
        original = Path.open

        def full(self, *args, **kwargs):
            if self.name == "cublas.dll" and args == ("xb",):
                raise OSError(errno.ENOSPC, "full")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", full)
    monkeypatch.setattr(model_catalog, "GPU_RUNTIME", bad)
    outcome = service(profile, client, asset=bad).fetch(repair=True)
    assert outcome.result == ("disk_full" if failure == "disk" else "local_error")
    assert svc.store.inspect().path == first.lease.path
    assert svc.store.inspect().result == "selected"
    assert not (profile / "escape").exists()
    with pytest.raises(ValueError):
        validate_catalog((replace(pair, files=(pair.files[0], pair.files[0])),))


@pytest.mark.parametrize("model", [VOSK, BASE, SMALL], ids=lambda a: a.id)
def test_double_audit_with_bounded_zip_and_probe(tmp_path, monkeypatch, model):
    compare = tmp_path / "local"
    compare.mkdir()
    file = pin("model.bin")
    (compare / file.name).write_bytes(BODY)
    asset = replace(model, files=(file,))
    if asset.archives:
        original = asset.archives[0]
        member = Member("vosk/model.bin", file)
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as package:
            package.writestr(member.path, BODY)
        data = payload.getvalue()
        archive = replace(original, file=pin(original.file.name, data), members=(member,))
        asset = replace(asset, archives=(archive,))
    else:
        data = BODY
    client = Responses(Reply(data, ETag='"a"'), Reply(data, ETag='"b"'),
                       Reply(BODY[-32:], 206, ETag='"b"', **{"Content-Range": "bytes 48-79/80"}))
    monkeypatch.setattr(model_mirror, "Client", lambda: client)
    work = tmp_path / "work"
    model_mirror.audit(asset, compare, work)
    report = json.loads((work / "report.json").read_bytes())
    assert report["passed"] and len(report["reads"]) == 2
    assert len(client.requests) == (3 if model == SMALL else 2)
    if model == SMALL:
        assert client.requests[-1][1:] == (48, '"b"')
    assert all("github" not in u for u, *_ in client.requests)


def test_redirects_keep_range_without_credentials(monkeypatch):
    client = Client()
    headers = []

    def respond(req, timeout):
        assert timeout == 15
        headers.append({k.lower(): v for k, v in req.header_items()})
        if len(headers) == 1:
            return Reply(status=302, Location="https://delivery.example/file")
        return Reply(BODY[8:], status=206)

    monkeypatch.setattr(client.opener, "open", respond)
    with client.get(SMALL.files[0].sources[0].url, 8, '"validator"') as reply:
        assert reply.redirects == [302]
    assert len(headers) == 2
    for request in headers:
        assert request["range"] == "bytes=8-" and request["if-range"] == '"validator"'
        assert not ({"authorization", "cookie", "proxy-authorization"} & set(request))


def test_cache_write_failure_race_and_deferred_retirement(profile, manual, monkeypatch):
    events = []
    svc = service(profile, asset=small(4), emit=events.append)
    old = svc.install(manual).lease
    cache = svc.store.root / "state" / old.generation / "verified.json"
    cache.unlink()
    original = model_store.atomic

    def fail(path, data, **kwargs):
        if path == cache:
            raise PermissionError("busy cache")
        original(path, data, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(model_store, "atomic", fail)
        assert old.recheck().lease
        assert any(e["result"] == "cache_error" for e in events)
        assert not cache.exists()
    assert old.recheck().lease and cache.exists()
    reader = Store(profile, svc.asset)
    acquire = reader._reader
    newer = []

    def publish_first(generation):
        if not newer:
            newer.append(svc.install(manual).lease)
        return acquire(generation)

    monkeypatch.setattr(reader, "_reader", publish_first)
    chosen = reader.inspect(use=True)
    assert chosen.lease and chosen.path == newer[0].path
    stray = old.path / "manual.txt"
    stray.write_text("unknown")
    old.close()
    assert stray.exists() and (old.path / "config.json").exists()
    assert any(e["result"] == "cleanup_deferred" and e["retained_bytes"] for e in events)
    stray.unlink()
    newer[0].close()
    assert not old.path.exists()
    chosen.lease.close()


def test_503_source_delay_and_failed_local_state(profile):
    client = Responses(Reply(status=503, **{"Retry-After": "45"}), Reply(status=403))
    svc = service(profile, client, clock=lambda: 100)
    assert svc.fetch().detail["retry_at"] == 145
    (svc.store.control / "huggingface.json").write_bytes(b"!")
    assert svc.fetch().result == "local_error"
    assert len(client.requests) == 2


def test_changed_identity_full_crash_and_corrupt_staging(profile):
    client = Responses(Reply(BODY[:8], ETag='"abc"', **{"Content-Length": str(len(BODY))}))
    svc = service(profile, client)
    svc.sleep = lambda _: setattr(svc, "cancelled", lambda: True)
    assert svc.fetch().result == "cancelled"
    path = svc.store.stage / "0.part"
    assert svc.plan().resumable_bytes == 8
    changed = replace(small(), revision="0" * 40)
    changed = replace(changed, files=(replace(pin("model.bin"),
                      sources=small_sources(changed, "model.bin", False)),))
    assert service(profile, asset=changed).plan().resumable_bytes == 0
    path.write_bytes(BODY)
    assert svc.plan().remaining_bytes == 0
    path.write_bytes(b"?" * len(BODY))
    assert svc.plan().remaining_bytes == len(BODY)
    client.answers.append(Reply())
    installed = service(profile, client).fetch()
    assert installed.lease and client.requests[-1][1:] == (0, "")
    installed.lease.close()


def test_fixture_snapshot_and_normal_build_are_isolated(tmp_path):
    from voice_muffin.core import model_catalog
    from voice_muffin.devtools.build_release import configure_snapshot

    original = Path(model_catalog.__file__).read_bytes()
    path = tmp_path / "src/voice_muffin/core/model_catalog.py"
    path.parent.mkdir(parents=True)
    path.write_bytes(original)
    configure_snapshot(tmp_path, small_fixture=False)
    assert path.read_bytes() == original
    configure_snapshot(tmp_path, small_fixture=True)
    assert path.read_bytes().replace(b"SMALL_FIXTURE = True", b"SMALL_FIXTURE = False") == original
    with pytest.raises(ValueError):
        configure_snapshot(tmp_path, small_fixture=False)


def test_real_loopback_primary_and_mirror_keep_independent_logs(profile, monkeypatch):
    import threading
    from contextlib import ExitStack
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from voice_muffin.core import model_http

    logs = [[], []]

    def handler(index):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                logs[index].append((self.path, self.headers.get("Authorization")))
                if not index:
                    self.send_error(404)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(BODY)))
                    self.end_headers()
                    self.wfile.write(BODY)

        return Handler

    with ExitStack() as stack:
        ports = []
        for i in range(2):
            server = stack.enter_context(HTTPServer(("127.0.0.1", 0), handler(i)))
            ports.append(server.server_port)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.shutdown)
        monkeypatch.setattr(model_http, "PORTS", ports)

        class Local(Client):
            def get(self, url, offset=0, validator=""):
                port = ports[int("github.com" in url)]
                return super().get(f"http://127.0.0.1:{port}/model.bin", offset, validator)

        result = service(profile, Local(fixture=True)).fetch()
        assert result.lease
        result.lease.close()
        assert logs == [[("/model.bin", None)], [("/model.bin", None)]]


@pytest.mark.parametrize("case", ["missing", "altered"])
def test_anonymous_verification_rejects_bad_material(tmp_path, monkeypatch, case):
    files = (pin("config.json"), pin("NOTICE"))
    client = Responses(Reply(), Reply(status=404) if case == "missing" else Reply(b"x" * len(BODY)))
    monkeypatch.setattr(model_mirror, "Client", lambda **_: client)
    monkeypatch.setattr(model_mirror, "release_files", lambda: files)
    with pytest.raises(ValueError, match="status=404" if case == "missing" else "hash_mismatch"):
        model_mirror.verify(tmp_path)
    assert all(url.startswith(model_mirror.MIRROR + "/") for url, *_ in client.requests)
