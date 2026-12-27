# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build the bundled unhinted faces: "Inter VM" for the GUI, "Noto Sans VM" for the chooser.

Run once, by hand, when the faces need regenerating; the product never
downloads or builds fonts at runtime. Download the pinned release archive
first, then run, with fontTools available (``pip install fonttools``):

    python -m voice_muffin.devtools.prepare_fonts inter Inter-4.1.zip
    python -m voice_muffin.devtools.prepare_fonts noto NotoSans-v2.015.zip

The archives are:

    https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip
    https://github.com/notofonts/latin-greek-cyrillic/releases/download/NotoSans-v2.015/NotoSans-v2.015.zip

Two changes are made to each upstream static TrueType face:

- Its TrueType hinting is removed. Windows GDI, which Tk and the chooser draw
  with, follows the instructions at small sizes by rounding capitals up to the
  pixel grid: 13 px Inter gets 11 px capitals instead of 9.5, and 21 px Noto
  Sans 16 px instead of 15, so text looks stretched. Without instructions the
  outlines keep their proportions at every size.
- Its family gets a " VM" suffix, because GDI prefers an installed font over a
  privately registered font of the same name, which would bring the hinting
  back on any machine that has the font installed. The OFL lets a modified
  font keep the name; neither font declares a Reserved Font Name.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Names that carry the family: family, unique id, full name, typographic
# family, WWS family. Copyright, trademark and description stay as written.
_FAMILY_NAME_IDS = (1, 3, 4, 16, 21)
_POSTSCRIPT_NAME_ID = 6
# Instruction tables and the device metrics computed from them.
_HINTING_TABLES = ("fpgm", "prep", "cvt ", "hdmx", "LTSH", "VDMX")
# gasp for every size: smooth symmetrically, never grid-fit.
_GASP_UNHINTED = 0x0002 | 0x0008


@dataclass(frozen=True)
class Face:
    member: str
    output: Path
    # Pins the upstream face itself when the archive's own digest is not pinned.
    member_sha256: str | None = None


@dataclass(frozen=True)
class FontSet:
    description: str  # what the faces are, for the source file
    upstream_family: str
    upstream_postscript: str
    family: str
    postscript: str
    project: str
    release: str
    archive_url: str
    archive_sha256: str | None
    license_file: str
    source_path: Path
    faces: tuple[Face, ...]

    @property
    def archive_name(self) -> str:
        return self.archive_url.rsplit("/", 1)[-1]


INTER = FontSet(
    description="Inter's static TrueType faces with their hinting removed and their family renamed",
    upstream_family="Inter",
    upstream_postscript="Inter",
    family="Inter VM",
    postscript="InterVM",
    project="https://github.com/rsms/inter",
    release="v4.1",
    archive_url="https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip",
    archive_sha256="9883fdd4a49d4fb66bd8177ba6625ef9a64aa45899767dde3d36aa425756b11e",
    license_file="Inter-LICENSE.txt",
    source_path=Path("fonts/Inter-SOURCE.txt"),
    faces=tuple(
        Face(f"extras/ttf/Inter-{style}.ttf", Path(f"fonts/InterVM-{style}.ttf"))
        for style in ("Regular", "Medium", "SemiBold", "Bold", "Italic", "BoldItalic")
    ),
)
NOTO_SANS = FontSet(
    description=(
        "Noto Sans Regular's static hinted TrueType face with its hinting removed and its"
        " family renamed"
    ),
    upstream_family="Noto Sans",
    upstream_postscript="NotoSans",
    family="Noto Sans VM",
    postscript="NotoSansVM",
    project="https://github.com/notofonts/latin-greek-cyrillic",
    release="NotoSans-v2.015",
    archive_url=(
        "https://github.com/notofonts/latin-greek-cyrillic/releases/download/"
        "NotoSans-v2.015/NotoSans-v2.015.zip"
    ),
    archive_sha256=None,
    license_file="NotoSans-LICENSE.txt",
    source_path=Path("fonts/NotoSans-SOURCE.txt"),
    faces=(
        Face(
            "NotoSans/hinted/ttf/NotoSans-Regular.ttf",
            Path("fonts/NotoSansVM-Regular.ttf"),
            "478c558ea716033cd60c03438f628dfa75694dcf6b5f6d505a2f05fd2b4f3823",
        ),
    ),
)
FONT_SETS = {"inter": INTER, "noto": NOTO_SANS}


def _renamed(text: str, font_set: FontSet) -> str:
    if text.startswith(font_set.upstream_family):
        return font_set.family + text[len(font_set.upstream_family):]
    # The unique id reads "4.001;RSMS;Inter-SemiBold" and the like.
    return text.replace(f"{font_set.upstream_postscript}-", f"{font_set.postscript}-")


def convert_face(data: bytes, font_set: FontSet) -> bytes:
    """Return ``data`` without TrueType hinting and with the family renamed."""

    from fontTools.ttLib import TTFont
    from fontTools.ttLib.tables import ttProgram

    # Keep the upstream timestamp, so the same archive always gives the same bytes.
    font: Any = TTFont(io.BytesIO(data), recalcTimestamp=False)
    for tag in _HINTING_TABLES:
        if tag in font:
            del font[tag]
    glyf = font["glyf"]
    for name in font.getGlyphOrder():
        glyph = glyf[name]
        if hasattr(glyph, "program"):
            empty = ttProgram.Program()
            empty.fromBytecode(b"")
            glyph.program = empty
    maxp = font["maxp"]
    for field in ("maxFunctionDefs", "maxInstructionDefs", "maxStackElements",
                  "maxSizeOfInstructions", "maxTwilightPoints", "maxStorage"):
        setattr(maxp, field, 0)
    font["gasp"].gaspRange = {0xFFFF: _GASP_UNHINTED}
    for record in font["name"].names:
        if record.nameID in _FAMILY_NAME_IDS:
            record.string = _renamed(record.toUnicode(), font_set)
        elif record.nameID == _POSTSCRIPT_NAME_ID:
            record.string = record.toUnicode().replace(
                font_set.upstream_postscript, font_set.postscript, 1
            )
    output = io.BytesIO()
    font.save(output)
    return output.getvalue()


def source_text(font_set: FontSet, key: str, entries: list[tuple[Face, bytes]]) -> str:
    lines = [
        f"Font: {font_set.family} ({font_set.description};",
        "see voice_muffin/devtools/prepare_fonts.py)",
        f"Upstream project: {font_set.project}",
        f"Release: {font_set.release}",
        f"Release archive: {font_set.archive_url}",
    ]
    if font_set.archive_sha256 is not None:
        lines.append(f"Archive SHA-256: {font_set.archive_sha256}")
    lines += [
        f"License: SIL Open Font License 1.1; see {font_set.license_file}",
        f"Generated by: python -m voice_muffin.devtools.prepare_fonts {key} {font_set.archive_name}",
    ]
    for face, data in entries:
        lines += ["", f"Archive member: {face.member}"]
        if face.member_sha256 is not None:
            lines.append(f"Archive member SHA-256: {face.member_sha256}")
        lines += [
            f"Imported filename: {face.output.as_posix()}",
            f"Imported byte size: {len(data)}",
            f"Imported SHA-256: {hashlib.sha256(data).hexdigest()}",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("font", choices=sorted(FONT_SETS), help="which bundled family to build")
    parser.add_argument("archive", type=Path, help="the family's pinned release archive")
    parser.add_argument(
        "--root", type=Path, default=Path("."), help="repository root (default: current directory)"
    )
    args = parser.parse_args(argv)
    font_set = FONT_SETS[args.font]
    try:
        import fontTools  # noqa: F401
    except ImportError:
        print("prepare_fonts needs fontTools: pip install fonttools", file=sys.stderr)
        return 2
    archive = args.archive.read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    if font_set.archive_sha256 is not None and digest != font_set.archive_sha256:
        print(f"archive SHA-256 {digest} is not the pinned {font_set.archive_sha256}", file=sys.stderr)
        return 1
    entries: list[tuple[Face, bytes]] = []
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        for face in font_set.faces:
            upstream = bundle.read(face.member)
            member_digest = hashlib.sha256(upstream).hexdigest()
            if face.member_sha256 is not None and member_digest != face.member_sha256:
                print(
                    f"{face.member} SHA-256 {member_digest} is not the pinned {face.member_sha256}",
                    file=sys.stderr,
                )
                return 1
            data = convert_face(upstream, font_set)
            (args.root / face.output).write_bytes(data)
            entries.append((face, data))
            print(f"{face.member} -> {face.output.as_posix()} ({len(data)} bytes)")
    (args.root / font_set.source_path).write_bytes(
        source_text(font_set, args.font, entries).encode("utf-8")
    )
    print(f"wrote {font_set.source_path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
