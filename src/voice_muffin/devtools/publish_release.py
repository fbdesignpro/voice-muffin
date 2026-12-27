# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Verify a completed receipt and upload only a draft to the selected GitHub repository."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import uuid
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from voice_muffin.devtools.build_release import (
    read_build_identity,
    signing_options,
    verify_release_signatures,
)
from voice_muffin.devtools.release_artifacts import (
    ASSETS,
    FEED,
    RECEIPT,
    Github,
    artifact_names,
    current_feed,
    file_record,
    normalized_repo,
    package_name,
    read_json,
    require_vpk,
    run_vpk,
    validate_assets,
    write_json,
)
from voice_muffin.release_identity import BUILD_SCHEMA, CHANNEL, PACK_ID, UPDATE_URL


def validate_receipt(repo_root: Path, receipt_path: Path, repo_url: str) -> dict[str, Any]:
    receipt = read_json(receipt_path)
    if receipt.get("small_fixture") is not False or receipt.get("candidate") is not True:
        raise ValueError("refusing non-candidate or fixture receipt")
    if not isinstance(receipt.get("signing"), dict) or receipt["signing"].get("status") != "SIGNED":
        raise ValueError("draft publication requires a SIGNED receipt")
    directory = receipt_path.parent
    identity = read_build_identity(repo_root)
    if not identity.stable:
        raise ValueError("publish requires a clean matching stable tag")
    if (receipt_path.name != RECEIPT or directory.name != identity.version
            or receipt["schema"] != "voice-muffin.release-receipt.v1"
            or receipt["commit"] != identity.commit or receipt["tag"] != identity.tag
            or receipt["pack_version"] != identity.version
            or receipt["pack_id"] != PACK_ID or receipt["channel"] != CHANNEL
            or receipt["repo_url"] != normalized_repo(repo_url)):
        raise ValueError("receipt identity, checkout or destination mismatch")
    names = artifact_names(identity.version, receipt["published_base"] is not None)
    if set(receipt["artifacts"]) != names or {p.name for p in directory.iterdir()} != names | {RECEIPT}:
        raise ValueError("release has missing or unexpected files")
    for name, expected in receipt["artifacts"].items():
        path = directory / name
        if path.resolve() != directory.resolve() / name or file_record(path) != expected:
            raise ValueError(f"artifact substituted or redirected: {name}")
    with zipfile.ZipFile(directory / package_name(identity.version)) as archive:
        import json

        manifest = json.loads(archive.read("lib/app/BUILD-INFO.json"))
    if manifest.get("small_fixture") is not False or manifest.get("candidate") is not True:
        raise ValueError("refusing non-candidate or fixture manifest")
    if (manifest["schema"] != BUILD_SCHEMA or manifest["pack_id"] != PACK_ID
            or manifest["native_extension"] != receipt["native"]
            or not receipt.get("decoder") or manifest.get("decoder") != receipt["decoder"]
            or manifest["version"] != identity.version
            or manifest["pack_version"] != identity.version or manifest["update_url"] != UPDATE_URL
            or manifest["source"] != {"commit": identity.commit, "dirty": False, "tag": identity.tag}):
        raise ValueError("full package manifest disagrees with stable checkout")
    feed = read_json(directory / FEED)
    if current_feed(feed, identity.version, directory, receipt["published_base"] is not None) != feed:
        raise ValueError("local feed contains unexpected entries")
    # Asset list must not introduce paths outside the receipt directory.
    validate_assets(directory, names)
    # A receipt can be edited. Recheck the actual artifacts against the local publisher.
    _, signer = signing_options(repo_root, required=True)
    assert signer is not None
    verify_release_signatures(directory, receipt, signer)
    return receipt


def verify_draft(github: Github, release: dict[str, Any], directory: Path,
                 receipt: dict[str, Any]) -> dict[str, Any]:
    if not release["draft"] or release["tag_name"] != receipt["tag"]:
        raise ValueError("uploaded release is not the requested draft")
    if github.tag_commit(receipt["tag"]) != receipt["commit"]:
        raise ValueError("remote tag changed during upload")
    expected = set(receipt["artifacts"]) - {ASSETS, FEED}
    remote = {a["name"] for a in release["assets"]}
    if expected | {FEED, "RELEASES"} != remote or len(release["assets"]) != len(remote):
        raise ValueError("draft asset listing differs")
    for name in expected:
        asset = github.asset(release, name)
        record = receipt["artifacts"][name]
        if asset["size"] != record["size"]:
            raise ValueError(f"remote asset size mismatch: {name}")
        if asset.get("digest"):
            if asset["digest"] != "sha256:" + record["sha256"]:
                raise ValueError(f"remote asset digest mismatch: {name}")
        else:
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / name
                github.download(asset, path)
                if file_record(path) != record:
                    raise ValueError(f"remote asset bytes mismatch: {name}")
    feed = github.asset_json(github.asset(release, FEED))
    actual = current_feed(feed, receipt["pack_version"], directory,
                          receipt["published_base"] is not None)
    local = read_json(directory / FEED)
    if sorted(actual["Assets"], key=lambda e: e["FileName"]) != sorted(
            local["Assets"], key=lambda e: e["FileName"]):
        raise ValueError("uploaded feed differs from validated local feed")
    if len(feed["Assets"]) != len(local["Assets"]):
        raise ValueError("uploaded feed references additional packages")
    return actual


def publish_release(repo_root: Path, receipt_path: Path, repo_url: str) -> str:
    receipt_path = receipt_path.resolve()
    receipt = validate_receipt(repo_root, receipt_path, repo_url)
    if not os.environ.get("GITHUB_TOKEN"):
        raise ValueError("GITHUB_TOKEN is required for draft upload")
    vpk = require_vpk(repo_root)
    github = Github(repo_url)
    if github.tag_commit(receipt["tag"]) != receipt["commit"]:
        raise ValueError("remote tag commit mismatch")
    base = github.published_base(receipt["pack_version"])
    if base != receipt["published_base"]:
        raise ValueError("published base changed since build")
    if base is not None:
        with tempfile.TemporaryDirectory(prefix="vm-publish-base-") as base_stage:
            github.stage_base(base, Path(base_stage), vpk)
    existing = [r for r in github.releases() if r["tag_name"] == receipt["tag"]]
    if existing:
        raise ValueError(f"release already exists; inspect {existing[0]['html_url']}")
    work = repo_root / "build/release"
    work.mkdir(parents=True, exist_ok=True)
    # Give the uploader immutable private inputs; local artifacts and receipt
    # are never regenerated or edited by the CLI.
    with tempfile.TemporaryDirectory(prefix="publish-", dir=work) as temp:
        stage = Path(temp)
        for name, expected in receipt["artifacts"].items():
            shutil.copy2(receipt_path.parent / name, stage / name)
            if file_record(stage / name) != expected:
                raise ValueError(f"artifact changed before upload: {name}")
        if validate_receipt(repo_root, receipt_path, repo_url) != receipt:
            raise ValueError("receipt changed before upload")
        if github.tag_commit(receipt["tag"]) != receipt["commit"]:
            raise ValueError("remote tag changed before upload")
        if github.published_base(receipt["pack_version"]) != base:
            raise ValueError("published base changed immediately before upload")
        try:
            run_vpk(vpk, "upload", "github", "--repoUrl", github.repo,
                    "--outputDir", str(stage), "--channel", CHANNEL,
                    "--tag", receipt["tag"], "--targetCommitish", receipt["commit"], github=True)
            drafts = [r for r in github.releases() if r["tag_name"] == receipt["tag"]]
            if len(drafts) != 1:
                raise ValueError("could not identify the uploaded draft")
            draft = github.json(f"/releases/{drafts[0]['id']}")
            feed = verify_draft(github, draft, stage, receipt)
            reports = work / "publish-reports"
            reports.mkdir(exist_ok=True)
            report = reports / f"{receipt['pack_version']}-{draft['id']}-{uuid.uuid4().hex}.json"
            write_json(report, {
                "release_id": draft["id"], "draft": draft["draft"], "tag": draft["tag_name"],
                "url": draft["html_url"], "commit": receipt["commit"], "repo": github.repo,
                "assets": [{k: asset.get(k) for k in ("id", "name", "size", "digest")}
                           for asset in draft["assets"]],
                "verified_artifacts": receipt["artifacts"], "uploaded_feed": feed,
            })
            print(f"Verified draft asset/feed report: {report}")
            return str(draft["html_url"])
        except Exception:
            # Never blindly retry: a partially created draft may already exist.
            print(f"Upload/read-back failed; inspect {github.repo}/releases for a partial draft.")
            try:
                for release in github.releases():
                    if release["tag_name"] == receipt["tag"]:
                        print(f"Existing release: {release['html_url']}")
            except Exception:  # noqa: BLE001 -- preserve the original failed check.
                print("Could not enumerate the partial draft; inspect the repository manually.")
            raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--repo-url", default=UPDATE_URL)
    args = parser.parse_args(argv)
    url = publish_release(Path.cwd(), args.receipt, args.repo_url)
    print(f"Verified draft: {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
