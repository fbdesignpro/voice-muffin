# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Release boundaries shared by the public checkout and the private local builder."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tools import setup_signing
from voice_muffin.devtools import build_release as builder
from voice_muffin.devtools.release_disclosure import check_bundle, check_snapshot


def _identity(stable: bool) -> builder.BuildIdentity:
    return builder.BuildIdentity("1.0.0", "a" * 40, "a" * 8, False, datetime.now(UTC),
                                 "v1.0.0" if stable else None)


@pytest.mark.parametrize("unsigned", [False, True])
def test_clean_release_refuses_unsigned_before_preflight(tmp_path, monkeypatch, unsigned):
    monkeypatch.setattr(builder, "read_build_identity", lambda _: _identity(True))
    monkeypatch.setattr(builder, "preflight", lambda _: pytest.fail("reached preflight"))
    monkeypatch.setattr(builder, "Github", lambda *_: pytest.fail("contacted GitHub"))
    with pytest.raises(ValueError, match="official releases"):
        builder.build_release(tmp_path, unsigned=unsigned)


def test_development_can_build_unsigned_even_with_an_active_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "read_build_identity", lambda _: _identity(False))
    assert builder.signing_options(tmp_path) == ([], None)
    assert builder.verify_signatures([], None) == {"status": "UNSIGNED"}
    settings = tmp_path / ".signing/signing.toml"
    settings.parent.mkdir()
    settings.write_text('sign_params="fixture"\nexpected_signer="CN=Example"\n')
    assert builder.signing_options(tmp_path, required=True)[1] == "CN=Example"
    monkeypatch.setattr(builder, "signing_options", lambda *_a, **_kw: pytest.fail("read signer"))

    class ReachedPreflight(Exception):
        pass

    def stop(_):
        raise ReachedPreflight

    monkeypatch.setattr(builder, "preflight", stop)
    with pytest.raises(ReachedPreflight):
        builder.build_release(tmp_path, unsigned=True)


@pytest.mark.parametrize("name", [
    "private/notes.md", "private_tools/extra.py", ".signing/account.json",
    "config/SIGNING.toml.disabled", "artifact-signing.json", "build/receipt.json",
    "keys/example.pfx", "docs/SIGNING.md", "release-build.json",
])
def test_private_file_rejected_in_public_source(tmp_path, name):
    with pytest.raises(ValueError, match="private release path"):
        check_snapshot(tmp_path, {name: b"fixture"})


@pytest.mark.parametrize("content", [
    # Construct examples at runtime so the test source itself can pass the export scan.
    json.dumps({"CodeSigningAccountName": __name__, "CertificateProfileName": "fixture"}).encode(),
    b'azure_trusted_sign_file = "example.json"',
    b"-----BEGIN " + b"PRIVATE KEY-----",
])
def test_renaming_private_material_does_not_bypass_review(tmp_path, content):
    with pytest.raises(ValueError, match="signing material"):
        check_snapshot(tmp_path, {"examples/other.txt": content})


def _bundle(root: Path, member: str, data: bytes) -> tuple[Path, Path]:
    bundle = root / "bundle"
    (bundle / "sources").mkdir(parents=True)
    notes = root / "notes.md"
    notes.write_text("Public release")
    with zipfile.ZipFile(bundle / "sources/voice-muffin.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, data)
    return bundle, notes


@pytest.mark.parametrize("member", [
    "tools/testing/model_fixture.py", "private/runbook.md", "src/voice_muffin/devtools/audit_port.py",
    "../README.md", "docs/old-plan.md", "src/voice_muffin/credentials.json",
])
def test_project_zip_checks_unexpected_entries(tmp_path, member):
    bundle, notes = _bundle(tmp_path, member, b"test")
    with pytest.raises(ValueError, match="unexpected project source"):
        check_bundle(tmp_path, bundle, notes, set())


@pytest.mark.parametrize("folder", ["private", ".signing"])
def test_identifiers_in_snapshot_bundle_notes_and_compressed_source(tmp_path, folder):
    policy = tmp_path / folder / "disclosure.toml"
    policy.parent.mkdir()
    policy.write_text('identifiers = ["fixture@invalid.example", "private-tenant-id"]')
    bundle, notes = _bundle(tmp_path, "README.md", b"fixture@invalid.example")
    with pytest.raises(ValueError, match="private identifier.*README"):
        check_bundle(tmp_path, bundle, notes, set())
    with pytest.raises(ValueError, match="private identifier"):
        check_snapshot(tmp_path, {"examples/readme.txt": b"PRIVATE-TENANT-ID"})
    # A harmless workstation path and public certificate details must pass.
    with zipfile.ZipFile(bundle / "sources/voice-muffin.zip", "w") as archive:
        archive.writestr("README.md", b"CN=Example Publisher, C=CA")
    library = bundle / "library.dll"
    library.write_bytes(rb"D:\Work\checkout\build\library.cpp")
    check_bundle(tmp_path, bundle, notes, set())
    notes.write_text("contact FIXTURE@invalid.example")
    with pytest.raises(ValueError, match="private identifier.*notes.md"):
        check_bundle(tmp_path, bundle, notes, set())
    notes.write_text("Public")
    library.write_bytes(b"x" * (1024 * 1024 - 5) + "Private-Tenant-Id".encode("utf-16le"))
    with pytest.raises(ValueError, match="private identifier.*library.dll"):
        check_bundle(tmp_path, bundle, notes, set())


def test_setup_needs_both_confirmations_and_saves_no_credentials(tmp_path, monkeypatch):
    directory = tmp_path / ".signing"
    directory.mkdir()
    config = directory / "signing.toml"
    metadata = directory / "artifact-signing.json"
    monkeypatch.setattr(setup_signing, "CONFIG", config)
    monkeypatch.setattr(setup_signing, "METADATA", metadata)
    monkeypatch.setattr(setup_signing.shutil, "which", lambda _: "az.cmd")
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: commands.append(command))
    subject = 'CN=Test "Publisher", L=Québec'
    monkeypatch.setattr(setup_signing, "subject_of", lambda _: subject)
    monkeypatch.setattr(setup_signing, "verify_signatures", lambda *_: None)
    folder = directory / "trial"
    folder.mkdir()
    for sign, enable in (("no", ""), ("SIGN", "stop"), ("SIGN", "ENABLE")):
        responses = iter(["https://eus.codesigning.azure.net/", "TestAccount", "Fixture", sign, enable])
        monkeypatch.setattr("builtins.input", lambda _, answers=responses: next(answers))
        setup_signing.setup(Path("tool"), Path("plugin"), folder, folder / "probe.exe")
        if sign == "no":
            assert len(commands) == 1 and commands[0][1] == "account"
        if enable != "ENABLE":
            assert not metadata.exists() and not config.exists()
    assert builder.signing_options(tmp_path, required=True)[1] == subject
    values = json.loads(metadata.read_text())
    assert set(values) == {"Endpoint", "CodeSigningAccountName", "CertificateProfileName",
                           "ExcludeCredentials"}
    assert "AzureCliCredential" not in values["ExcludeCredentials"]
    with pytest.raises(ValueError, match="overwritten"):
        setup_signing.setup(Path("tool"), Path("plugin"), folder, folder / "probe.exe")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Authenticode")
def test_untimestamped_signature_fails_even_with_matching_publisher(tmp_path, monkeypatch):
    run = subprocess.run

    def without_timestamp(command, **kwargs):
        fixture = (
            "function Get-AuthenticodeSignature {param($LiteralPath) "
            "@{Status='Valid';SignerCertificate=@{Subject='CN=Fixture';Thumbprint='AB'}}};"
        )
        return run([*command[:-1], fixture + command[-1]], **kwargs)

    monkeypatch.setattr(subprocess, "run", without_timestamp)
    with pytest.raises(ValueError, match="missing Authenticode timestamp: app.exe"):
        builder.verify_signatures([tmp_path / "app.exe"], "CN=Fixture")
