# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import zipfile

import pytest

from voice_muffin.devtools import release_artifacts as releases
from voice_muffin.release_identity import CHANNEL, PACK_ID


def _package(root, version="1.0.0", *, app_id=PACK_ID, channel=CHANNEL, kind="full"):
    path = root / releases.package_name(version, kind)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            f"{PACK_ID}.nuspec",
            f"<package><metadata><id>{app_id}</id><channel>{channel}</channel>"
            f"<version>{version}</version><releaseNotes>test note</releaseNotes>"
            "<releaseNotesHtml>test html</releaseNotesHtml></metadata></package>",
        )
    return path


def _entry(path, version="1.0.0", kind="Full"):
    return {"PackageId": PACK_ID, "Version": version, "Type": kind,
            "FileName": path.name, "Size": path.stat().st_size,
            "SHA256": releases.digest(path).upper(), "NotesMarkdown": "test note",
            "NotesHTML": "test html"}


@pytest.mark.parametrize("key,value", [
    ("FileName", "../bad.nupkg"), ("Size", 0), ("SHA256", "0" * 64),
    ("PackageId", "imposter"), ("Version", "2.0.0"), ("Type", "Delta"),
    ("NotesMarkdown", "wrong"), ("NotesHTML", "wrong"),
])
def test_current_feed_checks_identity_bytes_and_notes(tmp_path, key, value):
    package = _package(tmp_path)
    entry = _entry(package)
    assert releases.current_feed({"Assets": [entry]}, "1.0.0", tmp_path, False) == {"Assets": [entry]}
    entry[key] = value
    with pytest.raises(ValueError):
        releases.current_feed({"Assets": [entry]}, "1.0.0", tmp_path, False)


@pytest.mark.parametrize("app_id,channel", [("imposter", CHANNEL), (PACK_ID, "other")])
def test_package_metadata_rejects_wrong_id_or_channel(tmp_path, app_id, channel):
    package = _package(tmp_path, app_id=app_id, channel=channel)
    with pytest.raises(ValueError, match="package identity"):
        releases.package_metadata(package, "1.0.0")


@pytest.fixture
def github(tmp_path, monkeypatch):
    full = _package(tmp_path)
    published = {"id": 1, "tag_name": "v1.0.0", "draft": False, "prerelease": False,
                 "assets": [{"name": releases.FEED, "id": 10},
                            {"name": full.name, "id": 20, "size": full.stat().st_size,
                             "digest": "sha256:" + releases.digest(full)}]}
    draft = {"id": 99, "tag_name": "v2.0.0", "draft": True, "prerelease": False, "assets": []}
    github = releases.Github("https://github.com/OWNER/REPO/")
    monkeypatch.setattr(github, "releases", lambda: [draft, published])
    monkeypatch.setattr(github, "asset_json", lambda _: {"Assets": [_entry(full)]})
    monkeypatch.setattr(github, "download", lambda asset, target: target.write_bytes(full.read_bytes()))
    return github, full, published, draft


def test_published_base_ignores_competing_draft_and_stages_selected_asset(github, tmp_path):
    client, full, _, _ = github
    base = client.published_base("2.0.0")
    assert base is not None
    assert base["release_id"] == 1 and base["asset_id"] == 20
    assert base["sha256"] == releases.digest(full)
    stage = tmp_path / "stage"
    stage.mkdir()
    client.stage_base(base, stage, tmp_path / "vpk.exe")
    assert (stage / full.name).read_bytes() == full.read_bytes()
    with pytest.raises(ValueError, match="exceed"):
        client.published_base("1.0.0")


def test_first_release_only_after_successful_lookup(github, monkeypatch):
    client, _, _, draft = github
    monkeypatch.setattr(client, "releases", lambda: [draft])
    assert client.published_base("1.0.0") is None

    def offline():
        raise OSError("network failure")

    monkeypatch.setattr(client, "releases", offline)
    with pytest.raises(OSError, match="network"):
        client.published_base("1.0.0")


def test_wrong_or_incomplete_download_fails(github, tmp_path, monkeypatch):
    client, full, _, _ = github
    base = client.published_base("1.1.0")
    stage = tmp_path / "stage"
    stage.mkdir()

    def incomplete(_asset, target):
        target.with_suffix(".incomplete").write_bytes(b"partial")
        target.write_bytes(full.read_bytes())

    monkeypatch.setattr(client, "download", incomplete)
    with pytest.raises(ValueError, match="unexpected files"):
        client.stage_base(base, stage, tmp_path / "vpk.exe")


def test_bad_remote_base_digest_fails(github):
    client, _, published, _ = github
    published["assets"][1]["digest"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="metadata mismatch"):
        client.published_base("2.0.0")


def test_peels_annotated_remote_tag(monkeypatch):
    client = releases.Github("https://github.com/owner/repo")
    responses = {"/git/ref/tags/v1.0.0": {"object": {"type": "tag", "sha": "a"}},
                 "/git/tags/a": {"object": {"type": "tag", "sha": "b"}},
                 "/git/tags/b": {"object": {"type": "commit", "sha": "c" * 40}}}
    monkeypatch.setattr(client, "json", responses.__getitem__)
    assert client.tag_commit("v1.0.0") == "c" * 40


def test_cli_environment_discards_all_parent_overrides(monkeypatch):
    for name in ("vpk_channel", "VPK_SIGN_PARAMS", "VPK_PUBLISH", "VPK_REPO_URL", "VPK_TOKEN"):
        monkeypatch.setenv(name, "malicious inherited override")
    monkeypatch.setenv("GITHUB_TOKEN", "credential")
    monkeypatch.setenv("VM_TOOLCHAIN", "ok")
    regular = releases.vpk_environment()
    assert not any(k.upper().startswith("VPK_") for k in regular)
    assert "GITHUB_TOKEN" not in regular
    authenticated = releases.vpk_environment(github=True)
    assert {k.upper() for k in authenticated if k.upper().startswith("VPK_")} == {"VPK_TOKEN"}
    assert authenticated["VPK_TOKEN"] == "credential"
    assert authenticated["VM_TOOLCHAIN"] == "ok"


def test_asset_list_requires_exact_current_local_basenames(tmp_path):
    version = "1.0.0"
    names = releases.artifact_names(version, False)
    listing = [
        {"RelativeFileName": releases.package_name(version), "Type": "Full"},
        {"RelativeFileName": f"{PACK_ID}-win-Setup.exe", "Type": "Installer"},
        {"RelativeFileName": f"{PACK_ID}-win-Portable.zip", "Type": "Portable"},
    ]
    target = tmp_path / releases.ASSETS
    target.write_text(json.dumps(listing))
    releases.validate_assets(tmp_path, names)
    listing[0]["RelativeFileName"] = "../" + listing[0]["RelativeFileName"]
    target.write_text(json.dumps(listing))
    with pytest.raises(ValueError, match="unexpected"):
        releases.validate_assets(tmp_path, names)


@pytest.fixture
def completed_receipt(tmp_path, monkeypatch):
    import subprocess

    from voice_muffin.devtools import build_release
    from voice_muffin.devtools.build_release import SIGNED_PAYLOAD, read_build_identity
    from voice_muffin.release_identity import BUILD_SCHEMA, UPDATE_URL

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "user.name", "release fixture")
    version = tmp_path / "src/voice_muffin/__init__.py"
    version.parent.mkdir(parents=True)
    version.write_text('__version__ = "1.0.0"\n')
    (tmp_path / ".gitignore").write_text("dist/\nbuild/\n.signing/\n")
    git("add", ".")
    git("commit", "-m", "stable source")
    git("tag", "-a", "v1.0.0", "-m", "test tag")
    identity = read_build_identity(tmp_path)
    assert identity.stable
    directory = tmp_path / "dist/release/1.0.0"
    directory.mkdir(parents=True)
    full = _package(directory)
    with zipfile.ZipFile(full, "a") as archive:
        archive.writestr("lib/app/BUILD-INFO.json", json.dumps({
            "small_fixture": False, "candidate": True,
            "schema": BUILD_SCHEMA, "pack_id": PACK_ID, "version": "1.0.0",
            "pack_version": "1.0.0", "update_url": UPDATE_URL,
            "decoder": {"tree_sha256": "b" * 64, "decoder_pack_version": "1.0.0"},
            "native_extension": {"inputs": {}, "sha256": "a" * 64},
            "source": {"commit": identity.commit, "dirty": False, "tag": "v1.0.0"},
        }))
    setup = directory / f"{PACK_ID}-win-Setup.exe"
    portable = directory / f"{PACK_ID}-win-Portable.zip"
    with zipfile.ZipFile(portable, "w") as payload_zip, zipfile.ZipFile(full, "a") as package:
        for name, member in SIGNED_PAYLOAD.items():
            payload_zip.writestr(name, name.encode())
            package.writestr(f"lib/app/{member}", name.encode())
    setup.write_bytes(b"fixture setup" + full.read_bytes() + b"signature")
    settings = tmp_path / ".signing/signing.toml"
    settings.parent.mkdir()
    settings.write_text('sign_params = "/fd SHA256"\nexpected_signer = "CN=Fixture"\n')
    files = {name: {"status": "Valid", "subject": "CN=Fixture", "thumbprint": "AB"}
             for name in (setup.name, "Voice Muffin.exe", "VoiceMuffin.exe",
                          "VoiceMuffinGPU.exe", "Update.exe")}

    # Only the Windows certificate lookup is simulated. Check the real extracted files.
    def verify(paths, expected):
        assert expected == "CN=Fixture"
        assert {p.name for p in paths} == set(files)
        assert all(p.is_file() for p in paths)
        return {"status": "SIGNED", "files": files}

    monkeypatch.setattr(build_release, "verify_signatures", verify)
    releases.write_json(directory / releases.FEED, {"Assets": [_entry(full)]})
    releases.write_json(directory / releases.ASSETS, [
        {"RelativeFileName": full.name, "Type": "Full"},
        {"RelativeFileName": setup.name, "Type": "Installer"},
        {"RelativeFileName": portable.name, "Type": "Portable"},
    ])
    receipt = directory / releases.RECEIPT
    payload = {
        "signing": {"status": "SIGNED", "files": dict(files)},
        "small_fixture": False, "candidate": True,
        "schema": "voice-muffin.release-receipt.v1",
        "pack_id": PACK_ID, "pack_version": "1.0.0", "channel": CHANNEL,
        "repo_url": "https://github.com/owner/repo", "commit": identity.commit,
        "tag": "v1.0.0", "published_base": None,
        "decoder": {"tree_sha256": "b" * 64, "decoder_pack_version": "1.0.0"},
        "native": {"inputs": {}, "sha256": "a" * 64},
        "artifacts": {p.name: releases.file_record(p) for p in directory.iterdir()},
    }
    releases.write_json(receipt, payload)
    return tmp_path, receipt, payload


@pytest.mark.parametrize("damage", ["extra", "substitute", "dirty", "commit", "repo", "fixture", "manifest", "decoder"])
def test_publisher_rejects_invalid_local_receipt_before_network(completed_receipt, damage):
    from voice_muffin.devtools.publish_release import validate_receipt

    repo, path, payload = completed_receipt
    directory = path.parent
    url = payload["repo_url"]
    if damage == "fixture":
        payload.update(small_fixture=True, candidate=False)
        releases.write_json(path, payload)
    elif damage == "decoder":
        payload["decoder"]["tree_sha256"] = "e" * 64
        releases.write_json(path, payload)
    elif damage == "manifest":
        full = directory / releases.package_name("1.0.0")
        with zipfile.ZipFile(full) as archive:
            entries = {name: archive.read(name) for name in archive.namelist()}
        with zipfile.ZipFile(full, "w") as archive:
            for name, data in entries.items():
                if name == "lib/app/BUILD-INFO.json":
                    data = json.dumps({**json.loads(data), "small_fixture": True}).encode()
                archive.writestr(name, data)
        payload["artifacts"][full.name] = releases.file_record(full)
        releases.write_json(path, payload)
    elif damage == "extra":
        (directory / "unexpected").touch()
    elif damage == "substitute":
        (directory / f"{PACK_ID}-win-Setup.exe").write_bytes(b"wrong")
    elif damage == "dirty":
        (repo / "new.txt").touch()
    elif damage == "commit":
        payload["commit"] = "a" * 40
        releases.write_json(path, payload)
    elif damage == "repo":
        url += "-wrong"
    with pytest.raises(ValueError):
        validate_receipt(repo, path, url)


@pytest.mark.parametrize("damage", ["missing", "unsigned", "partial", "no_config", "portable", "setup"])
def test_signature_failure_blocks_publication_before_network(completed_receipt, damage, monkeypatch):
    from voice_muffin.devtools import publish_release as publisher

    repo, path, payload = completed_receipt
    monkeypatch.setattr(publisher, "Github", lambda *_: pytest.fail("reached GitHub"))
    monkeypatch.setenv("GITHUB_TOKEN", "fixture-only")
    if damage == "missing":
        del payload["signing"]
    elif damage == "unsigned":
        payload["signing"]["status"] = "UNSIGNED"
    elif damage == "partial":
        del payload["signing"]["files"]["VoiceMuffinGPU.exe"]
    elif damage == "no_config":
        (repo / ".signing/signing.toml").unlink()
    else:
        # Even a self-consistent receipt cannot substitute another signed payload.
        if damage == "portable":
            binary = path.parent / f"{PACK_ID}-win-Portable.zip"
            with zipfile.ZipFile(binary, "w") as archive:
                archive.writestr("Voice Muffin.exe", b"replacement")
        else:
            binary = path.parent / f"{PACK_ID}-win-Setup.exe"
            binary.write_bytes(b"unrelated setup")
        payload["artifacts"][binary.name] = releases.file_record(binary)
    releases.write_json(path, payload)
    with pytest.raises(ValueError, match="SIGNED|signing.toml|evidence|payload|embed"):
        publisher.publish_release(repo, path, payload["repo_url"])


@pytest.fixture
def fake_draft(completed_receipt, monkeypatch):
    from voice_muffin.devtools import publish_release as publisher

    repo, path, payload = completed_receipt
    client = releases.Github(payload["repo_url"])
    records = payload["artifacts"]
    binary_names = set(records) - {releases.FEED, releases.ASSETS}
    draft = {"id": 99, "tag_name": "v1.0.0", "draft": True,
             "html_url": payload["repo_url"] + "/releases/tag/v1.0.0",
             "assets": [{"id": i, "name": name, "size": records[name]["size"],
                         "digest": "sha256:" + records[name]["sha256"]}
                        for i, name in enumerate(binary_names, start=1)] +
                       [{"id": 100, "name": releases.FEED}, {"id": 101, "name": "RELEASES"}]}
    calls = []

    def runner(exe, *args, github=False):
        assert github
        assert args[:2] == ("upload", "github")
        assert "--publish" not in args and "--merge" not in args
        assert args[args.index("--targetCommitish") + 1] == payload["commit"]
        assert args[args.index("--tag") + 1] == payload["tag"]
        calls.append(args)

    monkeypatch.setenv("GITHUB_TOKEN", "fixture-only")
    monkeypatch.setattr(publisher, "Github", lambda _: client)
    monkeypatch.setattr(publisher, "require_vpk", lambda _: repo / "vpk.exe")
    monkeypatch.setattr(publisher, "run_vpk", runner)
    monkeypatch.setattr(client, "tag_commit", lambda _: payload["commit"])
    monkeypatch.setattr(client, "published_base", lambda _: None)
    monkeypatch.setattr(client, "releases", lambda: [draft] if calls else [])
    monkeypatch.setattr(client, "json", lambda endpoint: draft if endpoint == "/releases/99" else None)
    monkeypatch.setattr(client, "asset_json", lambda _: releases.read_json(path.parent / releases.FEED))
    return publisher, repo, path, payload, client, draft, calls


def test_draft_upload_once_then_readback_and_reject_retry(fake_draft):
    publisher, repo, path, payload, _, draft, calls = fake_draft
    assert publisher.publish_release(repo, path, payload["repo_url"]) == draft["html_url"]
    assert len(calls) == 1
    evidence = next((repo / "build/release/publish-reports").glob("*.json"))
    assert releases.read_json(evidence)["draft"] is True
    assert releases.read_json(evidence)["uploaded_feed"] == releases.read_json(path.parent / releases.FEED)
    assert releases.read_json(path) == payload
    with pytest.raises(ValueError, match="already exists"):
        publisher.publish_release(repo, path, payload["repo_url"])
    assert len(calls) == 1


@pytest.mark.parametrize("damage", ["tag", "base", "remote_hash", "remote_feed"])
def test_draft_publish_refuses_changed_remote_and_partial_readback(fake_draft, damage, monkeypatch):
    publisher, repo, path, payload, client, draft, calls = fake_draft
    if damage == "tag":
        monkeypatch.setattr(client, "tag_commit", lambda _: "wrong")
    elif damage == "base":
        monkeypatch.setattr(client, "published_base", lambda _: {"version": "0.9.0"})
    elif damage == "remote_hash":
        draft["assets"][0]["digest"] = "sha256:" + "0" * 64
    elif damage == "remote_feed":
        monkeypatch.setattr(client, "asset_json", lambda _: {"Assets": []})
    with pytest.raises(ValueError):
        publisher.publish_release(repo, path, payload["repo_url"])
    assert len(calls) == (1 if damage.startswith("remote_") else 0)
    assert not list((repo / "build/release/publish-reports").glob("*.json"))
