# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from voice_muffin.applications.catalog import (
    DEFAULT_APPLICATIONS_DIR,
    locate_default_application_catalog,
)
from voice_muffin.core import categories as categories_module
from voice_muffin.gui.fonts import GUI_FONT_ASSETS, locate_gui_font_asset
from voice_muffin.transcription.homophones import homophone_catalog_path
from voice_muffin.transcription.punctuation import (
    DEFAULT_SPOKEN_PUNCTUATION_DIR,
    locate_default_spoken_punctuation_catalog,
)
from voice_muffin.transcription.replacements import (
    DEFAULT_REPLACEMENTS_DIR,
    locate_default_replacement_catalog,
)


def test_source_distribution_ships_the_replacement_catalog(tmp_path: Path) -> None:
    # The catalog rides the recursive config/transcription rule in MANIFEST.in
    # rather than its own entry, so a real sdist is built instead of trusting
    # that the glob still covers a newly added asset.
    repository = Path(__file__).resolve().parents[1]
    outdir = tmp_path / "sdist"
    subprocess.run(
        (
            sys.executable,
            "-m",
            "build",
            "--sdist",
            "--no-isolation",
            "--outdir",
            str(outdir),
        ),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    archives = tuple(outdir.glob("voice_muffin-*.tar.gz"))
    assert len(archives) == 1

    # Every category file is shipped, not merely some file of each directory.
    category_files = [
        *locate_default_replacement_catalog().glob("*.yaml"),
        *locate_default_spoken_punctuation_catalog().glob("*.yaml"),
        *locate_default_application_catalog().glob("*.yaml"),
    ]
    assert category_files
    with tarfile.open(archives[0]) as archive:
        members = {
            PurePosixPath(name).relative_to(PurePosixPath(name).parts[0]).as_posix(): name
            for name in archive.getnames()
            if len(PurePosixPath(name).parts) > 1
        }
        # Local signing settings and private command packs must stay out of source releases.
        assert {"docs/windows-signing.md", "tools/setup_signing.py", "BUILDING.md",
                "RELEASING.md", "manual/start.md", "manual/assets/muffin.png",
                "manual/reference-sheet.html", "manual/assets/reference-sheet.png"}.issubset(members)
        for name in members:
            assert not name.startswith((".signing/", "private/", "private_tools/", "tools/testing/",
                                        "tests/private/", "config/commands/optional/"))
            assert PurePosixPath(name).name not in {
                "signing.toml", "artifact-signing.json", "disclosure.toml",
                "port_manifest.yaml", "audit_port.py",
            }
        for path in category_files:
            relative = path.resolve().relative_to(repository.resolve()).as_posix()
            packaged = archive.extractfile(members[relative])
            assert packaged is not None
            assert packaged.read() == path.read_bytes()
        shipped_homophones = homophone_catalog_path("en-US")
        homophones = archive.extractfile(members[shipped_homophones.as_posix()])
        assert homophones is not None
        assert homophones.read() == (repository / shipped_homophones).read_bytes()
        for relative in GUI_FONT_ASSETS:
            packaged = archive.extractfile(members[relative.as_posix()])
            assert packaged is not None
            assert packaged.read() == locate_gui_font_asset(relative).read_bytes()


@pytest.mark.parametrize(
    ("directory", "locate"),
    [
        (DEFAULT_REPLACEMENTS_DIR, locate_default_replacement_catalog),
        (DEFAULT_SPOKEN_PUNCTUATION_DIR, locate_default_spoken_punctuation_catalog),
        (DEFAULT_APPLICATIONS_DIR, locate_default_application_catalog),
    ],
)
def test_installed_catalog_discovery_uses_the_distribution_manifest(
    monkeypatch: Any,
    tmp_path: Path,
    directory: Path,
    locate: Callable[[], Path],
) -> None:
    # Wheel data files land beside the interpreter prefix, not inside the
    # package, so discovery falls through to the distribution's file list. A
    # category directory is found through any category file it contains.
    manifest_path = PurePosixPath(f"../../../{directory.as_posix()}/alpha.en-US.yaml")
    installed_file = tmp_path / "prefix" / directory / "alpha.en-US.yaml"
    installed_file.parent.mkdir(parents=True)
    installed_file.write_text("installed category", encoding="utf-8")
    missing_direct_path = tmp_path / "site-packages" / directory
    located: list[PurePosixPath] = []

    class FakeDistribution:
        files = (
            PurePosixPath("voice_muffin/core/categories.py"),
            # A like-named file elsewhere must not be mistaken for the catalog.
            PurePosixPath(f"../../../other/{directory.name}/alpha.en-US.yaml"),
            manifest_path,
        )

        def locate_file(self, path: str | PurePosixPath) -> Path:
            normalized = PurePosixPath(path)
            located.append(normalized)
            if normalized == manifest_path:
                return installed_file
            return missing_direct_path

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        categories_module,
        "__file__",
        str(tmp_path / "site-packages" / "voice_muffin" / "core" / "categories.py"),
    )
    monkeypatch.setattr(categories_module, "distribution", lambda name: FakeDistribution())

    assert locate() == installed_file.parent
    assert located == [PurePosixPath(directory.as_posix()), manifest_path]
