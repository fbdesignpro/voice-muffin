# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Velopack release feed, GitHub and artifact validation shared by build and publish."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from voice_muffin.release_identity import CHANNEL, PACK_ID, VELOPACK_VERSION

FEED = f"releases.{CHANNEL}.json"
ASSETS = f"assets.{CHANNEL}.json"
RECEIPT = "release-build.json"


def normalized_repo(url: str) -> str:
    match = re.fullmatch(r"https://github\.com/([\w.-]+)/([\w.-]+)/?", url, re.IGNORECASE | re.ASCII)
    if not match or any(part in {".", ".."} for part in match.groups()):
        raise ValueError("expected https://github.com/OWNER/REPO")
    return "https://github.com/" + "/".join(match.groups()).lower()


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {"size": path.stat().st_size, "sha256": digest(path)}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def vpk_environment(*, github: bool = False) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("VPK_") and k.upper() != "GITHUB_TOKEN"}
    if github and (token := os.environ.get("GITHUB_TOKEN")):
        env["VPK_TOKEN"] = token
    return env


def run_vpk(exe: Path, *args: str, github: bool = False) -> str:
    # Do not echo argv or output: signing parameters and SDK diagnostics can contain secrets.
    result = subprocess.run([str(exe), "-x", "--skip-updates", *args],
                            env=vpk_environment(github=github), capture_output=True, check=False,
                            text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"vpk {args[0]} failed (exit {result.returncode})")
    return result.stdout


def require_vpk(repo_root: Path) -> Path:
    exe = repo_root / "build/release/tools/vpk.exe"
    if not exe.is_file():
        raise FileNotFoundError(f"install vpk {VELOPACK_VERSION} at {exe}")
    version = run_vpk(exe, "--help")
    if not re.search(rf"\b{re.escape(VELOPACK_VERSION)}\b", version):
        raise RuntimeError(f"vpk {VELOPACK_VERSION} required")
    run_vpk(exe, "pack", "--vhelp")
    return exe


def package_name(version: str, kind: str = "full") -> str:
    return f"{PACK_ID}-{version}-{kind}.nupkg"


def artifact_names(version: str, delta: bool) -> set[str]:
    names = {f"{PACK_ID}-win-Setup.exe", f"{PACK_ID}-win-Portable.zip",
             package_name(version), FEED, ASSETS}
    if delta:
        names.add(package_name(version, "delta"))
    return names


def xml_fields(raw: bytes) -> dict[str, str]:
    root = ElementTree.fromstring(raw)
    return {node.tag.rsplit("}", 1)[-1].lower(): node.text or "" for node in root.iter()}


def package_metadata(path: Path, version: str) -> dict[str, str]:
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".nuspec") and "/" not in n]
        if len(names) != 1:
            raise ValueError(f"ambiguous nuspec in {path.name}")
        fields = xml_fields(archive.read(names[0]))
    if (fields.get("id"), fields.get("version"), fields.get("channel")) != (
            PACK_ID, version, CHANNEL):
        raise ValueError(f"incorrect package identity in {path.name}: {fields}")
    return fields


def feed_entries(feed: Any) -> list[dict[str, Any]]:
    entries = feed["Assets"]
    if not isinstance(entries, list):
        raise TypeError("invalid release feed")
    return entries


def verify_entry(entry: dict[str, Any], path: Path, version: str, kind: str) -> None:
    if (entry["PackageId"], entry["Version"], entry["Type"], entry["FileName"]) != (
            PACK_ID, version, kind, path.name):
        raise ValueError(f"invalid feed identity: {path.name}")
    if entry["Size"] != path.stat().st_size or entry["SHA256"].lower() != digest(path):
        raise ValueError(f"release feed hash/size mismatch: {path.name}")
    fields = package_metadata(path, version)
    for key, field in (("NotesMarkdown", "releasenotes"), ("NotesHTML", "releasenoteshtml")):
        if str(entry.get(key) or "").strip() != fields.get(field, "").strip():
            raise ValueError(f"release notes mismatch: {path.name} {key}")


def current_feed(feed: Any, version: str, directory: Path, delta: bool) -> dict[str, Any]:
    entries = [e for e in feed_entries(feed) if e["Version"] == version]
    kinds = ["Full", "Delta"] if delta else ["Full"]
    if sorted(e["Type"] for e in entries) != sorted(kinds):
        raise ValueError("missing, duplicate or unexpected current feed entries")
    for entry in entries:
        kind = entry["Type"]
        verify_entry(entry, directory / package_name(version, kind.lower()), version, kind)
    return {"Assets": entries}


def validate_assets(directory: Path, names: set[str]) -> None:
    rows = read_json(directory / ASSETS)
    expected = names - {ASSETS, FEED}
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("asset list has incorrect entry count")
    kinds = {"-Setup.exe": "Installer", "-Portable.zip": "Portable",
             "-full.nupkg": "Full", "-delta.nupkg": "Delta"}
    seen = set()
    for row in rows:
        name = row["RelativeFileName"]
        if name not in expected or name in seen or Path(name).name != name:
            raise ValueError(f"asset list has unexpected file: {name}")
        kind = next((kind for suffix, kind in kinds.items() if name.endswith(suffix)), None)
        if row["Type"] != kind or set(row) != {"RelativeFileName", "Type"}:
            raise ValueError(f"asset list has incorrect type or fields: {name}")
        seen.add(name)
    if seen != expected:
        raise ValueError("asset list differs from current release files")


class Github:
    def __init__(self, repo: str) -> None:
        self.repo = normalized_repo(repo)
        self.api = "https://api.github.com/repos/" + self.repo.removeprefix("https://github.com/")

    def request(self, endpoint: str, *, binary: bool = False) -> Any:
        headers = {"Accept": "application/octet-stream" if binary else "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28"}
        request = urllib.request.Request(self.api + endpoint, headers=headers)
        if token := os.environ.get("GITHUB_TOKEN"):
            # Asset downloads can redirect to an object host; never forward credentials.
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        return urllib.request.urlopen(request, timeout=60)

    def json(self, endpoint: str) -> Any:
        with self.request(endpoint) as response:
            return json.load(response)

    def releases(self) -> list[dict[str, Any]]:
        result = []
        for page in range(1, 10001):
            rows = self.json(f"/releases?per_page=100&page={page}")
            result.extend(rows)
            if len(rows) < 100:
                return result
        raise RuntimeError("GitHub release pagination limit exceeded")

    def tag_commit(self, tag: str) -> str:
        obj = self.json(f"/git/ref/tags/{tag}")["object"]
        for _ in range(32):
            if obj["type"] == "commit":
                return str(obj["sha"])
            if obj["type"] != "tag":
                break
            obj = self.json(f"/git/tags/{obj['sha']}")["object"]
        raise ValueError(f"remote {tag} does not resolve to a commit")

    @staticmethod
    def asset(release: dict[str, Any], name: str) -> dict[str, Any]:
        matches = [a for a in release["assets"] if a["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one GitHub asset {name} on {release['tag_name']}")
        return matches[0]

    def asset_response(self, asset: dict[str, Any]) -> Any:
        # The anonymous assets REST endpoint can return metadata instead of
        # binary bytes. Use the public download URL only for anonymous access.
        if not os.environ.get("GITHUB_TOKEN") and asset.get("browser_download_url"):
            url = urllib.parse.urlsplit(asset["browser_download_url"])
            prefix = urllib.parse.urlsplit(self.repo).path + "/releases/download/"
            if url.scheme != "https" or url.netloc.casefold() != "github.com" or not url.path.casefold().startswith(prefix.casefold()):
                raise ValueError("GitHub returned an asset URL outside the selected repository")
            return urllib.request.urlopen(asset["browser_download_url"], timeout=60)
        return self.request(f"/releases/assets/{asset['id']}", binary=True)

    def asset_json(self, asset: dict[str, Any]) -> Any:
        with self.asset_response(asset) as response:
            return json.load(response)

    def download(self, asset: dict[str, Any], target: Path) -> None:
        import shutil

        with self.asset_response(asset) as response, target.open("xb") as file:
            shutil.copyfileobj(response, file)

    def published_base(self, version: str) -> dict[str, Any] | None:
        candidates = []
        for release in self.releases():
            if release["draft"] or release["prerelease"]:
                continue
            match = re.fullmatch(r"v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)",
                                 release["tag_name"])
            if match:
                candidates.append((tuple(map(int, match.groups())), release))
            elif any(a["name"] == FEED for a in release["assets"]):
                raise ValueError(f"ambiguous published release tag {release['tag_name']}")
        if not candidates:
            return None
        numeric, release = max(candidates, key=lambda pair: pair[0])
        if sum(candidate == numeric for candidate, _ in candidates) != 1:
            raise ValueError("ambiguous published release version")
        if numeric >= tuple(map(int, version.split("."))):
            raise ValueError("new stable version must exceed the published version")
        base = ".".join(map(str, numeric))
        name = package_name(base)
        feed = self.asset_json(self.asset(release, FEED))
        matches = [e for e in feed_entries(feed) if e["FileName"] == name]
        if len(matches) != 1:
            raise ValueError("ambiguous/missing published base feed entry")
        entry = matches[0]
        if (entry["PackageId"], entry["Version"], entry["Type"]) != (PACK_ID, base, "Full"):
            raise ValueError("wrong published base identity")
        asset = self.asset(release, name)
        sha = entry["SHA256"].lower()
        if (not re.fullmatch("[0-9a-f]{64}", sha) or entry["Size"] != asset["size"]
                or asset.get("digest") not in (None, f"sha256:{sha}")):
            raise ValueError("published base asset metadata mismatch")
        return {"tag": release["tag_name"], "release_id": release["id"], "asset_id": asset["id"],
                "version": base, "filename": name, "size": asset["size"], "sha256": sha}

    def stage_base(self, base: dict[str, Any], stage: Path, vpk: Path) -> None:
        target = stage / base["filename"]
        releases = self.releases()
        applicable = [r for r in releases if not r["prerelease"]]
        # Only delegate selection when exactly one regular release is visible
        # and it is the preselected published base. Drafts can otherwise win.
        if len(applicable) == 1 and applicable[0]["id"] == base["release_id"] and not applicable[0]["draft"]:
            run_vpk(vpk, "download", "github", "--repoUrl", self.repo,
                    "--channel", CHANNEL, "--outputDir", str(stage), github=True)
        else:
            release = next((r for r in releases if r["id"] == base["release_id"]), None)
            if release is None or release["draft"] or release["prerelease"]:
                raise ValueError("published base disappeared during staging")
            asset = self.asset(release, base["filename"])
            if asset["id"] != base["asset_id"]:
                raise ValueError("published base asset changed during staging")
            self.download(asset, target)
        if set(stage.iterdir()) != {target}:
            raise ValueError("unexpected files in base download stage (missing or incomplete package)")
        if file_record(target) != {"size": base["size"], "sha256": base["sha256"]}:
            raise ValueError("downloaded base size/digest mismatch")
        package_metadata(target, base["version"])
