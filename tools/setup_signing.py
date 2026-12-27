# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Interactive setup for this checkout. No signing until the user types SIGN."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from voice_muffin.devtools.build_release import (
    signing_options,
    verify_release_signatures,
    verify_signatures,
)
from voice_muffin.devtools.release_artifacts import (
    file_record,
    package_name,
    require_vpk,
    vpk_environment,
)
from voice_muffin.release_identity import PACK_ID, VELOPACK_VERSION, is_pack_version

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / ".signing"
CONFIG = HERE / "signing.toml"
METADATA = HERE / "artifact-signing.json"
# Use the user selected in az login even on workstations with multiple Azure identities.
EXCLUDE = [
    "EnvironmentCredential", "WorkloadIdentityCredential", "ManagedIdentityCredential",
    "SharedTokenCacheCredential", "VisualStudioCredential", "VisualStudioCodeCredential",
    "AzurePowerShellCredential", "AzureDeveloperCliCredential", "InteractiveBrowserCredential",
]


def signing_tools() -> tuple[Path, Path]:
    vpk = require_vpk(ROOT)
    version = VELOPACK_VERSION
    vendor = vpk.parent / f".store/vpk/{version}/vpk/{version}/vendor/signing"
    tool = (vendor / "signtool.exe").resolve(strict=True)
    plugin = (vendor / "Azure.CodeSigning.Dlib.dll").resolve(strict=True)
    print(f"Velopack {version}\nSignTool {tool}\nAzure plugin {plugin}")
    return tool, plugin


def make_probe(folder: Path) -> Path:
    # Only sign a no-op built from this source, never a supplied executable.
    source = folder / "Probe.cs"
    source.write_text("class Probe { public static int Main() { return 0; } }", encoding="ascii")
    probe = folder / "VoiceMuffinSigningProbe.exe"
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([compiler, "/nologo", "/noconfig", f"/out:{probe}", source], check=True)
    return probe


def subject_of(path: Path) -> str:
    # Capture the exact Windows subject before configuring any release builds.
    command = (
        "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false);"
        "$s=Get-AuthenticodeSignature -LiteralPath $env:VM_SIGNATURE_PATH;"
        "if ($s.Status -ne 'Valid' -or !$s.TimeStamperCertificate) {throw 'Invalid or missing timestamp'};"
        "$s.SignerCertificate.Subject"
    )
    return subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-Command", command],
        env={**os.environ, "VM_SIGNATURE_PATH": str(path)}, encoding="utf-8",
    ).strip()


def get_metadata() -> dict[str, object]:
    endpoint = input("Account endpoint URI from Azure > Overview: ").strip().lower().rstrip("/")
    if not re.fullmatch(r"https://[a-z0-9]+\.codesigning\.azure\.net", endpoint):
        raise ValueError("Use the HTTPS regional endpoint from the Artifact Signing account.")
    account = input("Artifact Signing account name: ").strip()
    profile = input("Public Trust certificate profile name: ").strip()
    if not all(re.fullmatch("[A-Za-z0-9-]+", name) for name in (account, profile)):
        raise ValueError("Enter just the resource names, without paths or spaces.")
    return {"Endpoint": endpoint, "CodeSigningAccountName": account,
            "CertificateProfileName": profile, "ExcludeCredentials": EXCLUDE}


def setup(tool: Path, plugin: Path, folder: Path, probe: Path) -> None:
    """Make one live test request, then let the maintainer inspect the publisher."""
    if CONFIG.exists() or METADATA.exists():
        raise ValueError("Existing local configuration found. No files were overwritten.")
    cli = shutil.which("az.cmd") or shutil.which("az")
    if not cli:
        raise ValueError("Install Microsoft.AzureCLI, open a fresh PowerShell and run az login.")
    subprocess.run([cli, "account", "show", "--query",
                    "{User:user.name,Subscription:name,Tenant:tenantId}", "-o", "table"], check=True)
    metadata = get_metadata()
    print("Check the Azure user above and this Public Trust profile:")
    print(metadata["Endpoint"], metadata["CodeSigningAccountName"], metadata["CertificateProfileName"])
    if input("Type SIGN to request one real Azure signature on a no-op test EXE: ").strip() != "SIGN":
        print("Cancelled before signing.")
        return
    trial = folder / METADATA.name
    trial.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    subprocess.run([tool, "sign", "/v", "/fd", "SHA256", "/tr", "http://timestamp.acs.microsoft.com",
                    "/td", "SHA256", "/dlib", plugin, "/dmdf", trial, probe],
                   check=True, env=vpk_environment())
    subprocess.run([tool, "verify", "/pa", "/tw", "/v", probe], check=True)
    subject = subject_of(probe)
    if not subject:
        raise ValueError("Missing publisher subject.")
    verify_signatures([probe], subject)
    print(f"Valid timestamped signature.\nPublisher subject: {subject}")
    print("Compare this publisher with the Azure certificate subject preview.")
    if input("Type ENABLE to sign future release builds in this checkout: ").strip() != "ENABLE":
        print("Test complete. Signing configuration left unchanged.")
        return
    # Azure rotates signing certificates. Match the stable subject instead of a thumbprint.
    options = folder / CONFIG.name
    options.write_text(f'azure_trusted_sign_file = "{METADATA.name}"\n'
                       f'expected_signer = {json.dumps(subject, ensure_ascii=False)}\n',
                       encoding="utf-8")
    # Windows rename refuses existing files. Activate only after the metadata is in place.
    trial.rename(METADATA)
    options.rename(CONFIG)
    print(f"Enabled {CONFIG}\n{METADATA}\nNext run .\\build-release.bat")


def verify_release(receipt: Path) -> None:
    # A development build can be verified here without ever becoming publishable.
    _, expected = signing_options(ROOT, required=True)
    assert expected is not None
    data = json.loads(receipt.read_text(encoding="utf-8"))
    version = data["pack_version"]
    if not is_pack_version(version) or data["pack_id"] != PACK_ID:
        raise ValueError("Invalid Voice Muffin release identity.")
    for name in (f"{PACK_ID}-win-Setup.exe", f"{PACK_ID}-win-Portable.zip", package_name(version)):
        if file_record(receipt.parent / name) != data["artifacts"][name]:
            raise ValueError(f"Receipt hash or size mismatch for {name}")
    verify_release_signatures(receipt.parent, data, expected)
    for name in data["signing"]["files"]:
        print(f"Valid and timestamped: {name}")
    print(f"Verified {version} signed by {expected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--check", action="store_true", help="Check local tools without signing.")
    commands.add_argument("--verify", type=Path, metavar="RECEIPT", help="Verify a completed build.")
    args = parser.parse_args()
    if sys.platform != "win32":
        sys.exit("Windows signing requires a Windows build machine.")
    if args.verify:
        verify_release(args.verify.resolve(strict=True))
        return
    tool, plugin = signing_tools()
    HERE.mkdir(exist_ok=True)
    # Activation uses a no-overwrite rename, so stage on the same volume as the checkout.
    with TemporaryDirectory(prefix="vm-signing-", dir=HERE) as temp:
        folder = Path(temp)
        probe = make_probe(folder)
        if args.check:
            print(f"Local probe compiled. Azure CLI: {shutil.which('az') or 'not found'}")
            _, signer = signing_options(ROOT)
            print(f"Signing configured: {bool(signer)}. No signing request made.")
            return
        setup(tool, plugin, folder, probe)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        sys.exit(f"Signing check failed: {exc}")
