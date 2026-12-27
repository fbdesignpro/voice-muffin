# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The shipped per-locale sound-alike lists (M200).

One generated file gives each heard word its closest-sounding ordinary words
with a sound similarity, so `correct that` can offer "peach" for "beach"
without any pronunciation work at run time: lookup is by spelling.

The header is read when configuration loads and is the file's identity; its
`body` digest makes that identity cover the content. The body (about 1.7 MB)
is parsed on first use, never at configuration load, and checked against the
digest then. A body that fails the check or does not parse leaves the source
unavailable, and `correct that` opens with its other sources.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from voice_muffin.lexicon.common_words import fold_word, locate_shipped_word_list

SOUND_ALIKES_SCHEMA_VERSION = 1
# Resource bound on the generated file, not a preference.
SOUND_ALIKES_MAX_FILE_BYTES = 32 * 1024 * 1024

_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HEADER_RE = re.compile(r"^#\s*([a-z_]+)\s*:\s*(.*?)\s*$")
# One entry line: the heard word, then `target:similarity` items, two decimals.
_ENTRY_RE = re.compile(r"[^\s:]+(?: [^\s:]+:(?:0\.\d\d|1\.00))+")
# Header fields that only describe the file; everything else is identity.
_INFORMATIONAL = frozenset({"licence", "attribution", "generated_by"})
_REQUIRED = (
    "schema_version", "locale", "provider", "frequencies", "phone_distances",
    "extra_words", "exclusions", "target_min_count", "min_similarity",
    "max_per_word", "words", "entries", "body",
)


class SoundAlikesLoadError(ValueError):
    """The body cannot be used: it differs from its header's digest, or does not parse."""


def sound_alikes_path(locale: str) -> Path:
    """Where a locale's shipped list lives, relative to the repository or install root."""

    return Path(f"config/transcription/sound-alikes.{locale}.txt")


def sound_alike_exclusions_path(locale: str) -> Path:
    """The reviewed target exclusions; read by the generator only."""

    return Path(f"config/transcription/sound-alike-exclusions.{locale}.txt")


@dataclass(frozen=True)
class SoundAlike:
    target: str
    similarity: float


@dataclass(frozen=True)
class SoundAlikesHeader:
    """The generation parameters and input identities a sound-alike file was built from."""

    schema_version: int
    locale: str
    provider: str
    frequencies: str
    phone_distances: str
    extra_words: str
    exclusions: str
    target_min_count: int
    min_similarity: float
    max_per_word: int
    words: int
    entries: int
    body: str

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != SOUND_ALIKES_SCHEMA_VERSION:
            raise ValueError("unsupported sound-alike schema_version")
        if not isinstance(self.locale, str) or _LOCALE_RE.fullmatch(self.locale) is None:
            raise ValueError("sound-alike locale is invalid")
        if not isinstance(self.provider, str) or not self.provider:
            raise ValueError("sound-alike provider must be named")
        for name in ("frequencies", "phone_distances", "body"):
            if _SHA256_RE.fullmatch(getattr(self, name)) is None:
                raise ValueError(f"sound-alike {name} must be a SHA-256 digest")
        for name in ("extra_words", "exclusions"):
            value = getattr(self, name)
            if value != "none" and _SHA256_RE.fullmatch(value) is None:
                raise ValueError(f"sound-alike {name} must be a SHA-256 digest or none")
        for name in ("target_min_count", "max_per_word", "words", "entries"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"sound-alike {name} must be a non-negative integer")
        # The run-time score rescales [min_similarity, 1] onto [-1, 1], so the
        # bounds would divide by zero or admit unrelated sounds.
        if isinstance(self.min_similarity, bool) or not isinstance(self.min_similarity, float):
            raise TypeError("sound-alike min_similarity must be a number")
        if not 0.0 < self.min_similarity < 1.0:
            raise ValueError("sound-alike min_similarity must lie strictly between 0 and 1")

    def identity(self) -> dict[str, object]:
        """Every identifying field, for the configuration generation."""

        return {name: getattr(self, name) for name in _REQUIRED}


class _Body:
    """The parsed body, filled once under a lock; the first failure is kept."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.lines: Mapping[str, str] | None = None
        self.error: str | None = None


@dataclass(frozen=True)
class SoundAlikes:
    """One locale's sound-alike lists: header now, body on first use."""

    header: SoundAlikesHeader
    path: Path = field(compare=False)
    _body: _Body = field(init=False, repr=False, compare=False, default_factory=_Body)

    @property
    def locale(self) -> str:
        return self.header.locale

    @property
    def loaded(self) -> bool:
        return self._body.lines is not None

    @property
    def error(self) -> str | None:
        """Why the body is unusable, once a load has been attempted."""

        return self._body.error

    def load(self) -> None:
        """Parse and check the body once; raises `SoundAlikesLoadError` then and on every later call."""

        body = self._body
        with body.lock:
            if body.lines is not None:
                return
            if body.error is None:
                try:
                    body.lines = _parse_body(self.path, self.header)
                    return
                except (OSError, ValueError) as exc:
                    body.error = f"{self.path}: {exc}"
            raise SoundAlikesLoadError(body.error)

    def target_id(self, target: str) -> str:
        """A stable row id for one target word; ids are unique only within the source."""

        encoded = json.dumps(["sound_alike", self.locale, fold_word(target)], ensure_ascii=False)
        return "sound_alike_" + sha256(encoded.encode("utf-8")).hexdigest()

    def lookup(self, word: str) -> tuple[SoundAlike, ...]:
        """The word's listed sound-alikes, best first; () when it has none."""

        self.load()
        lines = self._body.lines
        assert lines is not None
        rest = lines.get(fold_word(word))
        if rest is None:
            return ()
        result: list[SoundAlike] = []
        for item in rest.split(" "):
            target, _, similarity = item.rpartition(":")
            result.append(SoundAlike(target, float(similarity)))
        return tuple(result)


def _header_value(key: str, raw: str) -> object:
    if key == "provider":
        value = json.loads(raw)
        if not isinstance(value, str):
            raise ValueError("sound-alike provider must be a JSON string")
        return value
    if key in {"schema_version", "target_min_count", "max_per_word", "words", "entries"}:
        if not (raw.isascii() and raw.isdigit()):
            raise ValueError(f"sound-alike {key} must be a non-negative integer")
        return int(raw)
    if key == "min_similarity":
        try:
            return float(raw)
        except ValueError as exc:
            raise ValueError("sound-alike min_similarity must be a number") from exc
    return raw


def parse_sound_alikes_header(lines: list[str], *, description: str) -> SoundAlikesHeader:
    """The `# key: value` header; unknown keys are refused, informational ones skipped."""

    values: dict[str, object] = {}
    for line in lines:
        match = _HEADER_RE.fullmatch(line)
        if match is None:
            continue
        key, raw = match.group(1), match.group(2)
        if key in _INFORMATIONAL:
            continue
        if key not in _REQUIRED:
            raise ValueError(f"{description}: unknown header key {key!r}")
        if key in values:
            raise ValueError(f"{description}: duplicate header key {key!r}")
        try:
            values[key] = _header_value(key, raw)
        except ValueError as exc:
            raise ValueError(f"{description}: {exc}") from exc
    missing = [key for key in _REQUIRED if key not in values]
    if missing:
        raise ValueError(f"{description}: missing header key(s): {', '.join(missing)}")
    try:
        return SoundAlikesHeader(**values)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description}: {exc}") from exc


def _split(contents: bytes) -> tuple[list[str], bytes]:
    """Header lines (decoded, without endings) and the body bytes after them."""

    if contents.startswith(b"\xef\xbb\xbf"):
        raise ValueError("a sound-alike file must be UTF-8 without a byte-order mark")
    header: list[str] = []
    offset = 0
    while offset < len(contents) and contents.startswith(b"#", offset):
        end = contents.find(b"\n", offset)
        end = len(contents) if end < 0 else end + 1
        header.append(contents[offset:end].decode("utf-8").rstrip("\r\n"))
        offset = end
    return header, contents[offset:]


def read_sound_alikes_header(path: Path) -> SoundAlikesHeader:
    """Read the header only: the leading run of `#` lines."""

    header: list[bytes] = []
    with path.open("rb") as stream:
        first = True
        for line in stream:
            if first and line.startswith(b"\xef\xbb\xbf"):
                raise ValueError(f"sound-alikes {path}: UTF-8 without a byte-order mark is required")
            first = False
            if not line.startswith(b"#"):
                break
            header.append(line)
    return parse_sound_alikes_header(
        [line.decode("utf-8").rstrip("\r\n") for line in header], description=f"sound-alikes {path}"
    )


def _parse_body(path: Path, header: SoundAlikesHeader) -> Mapping[str, str]:
    with path.open("rb") as stream:
        contents = stream.read(SOUND_ALIKES_MAX_FILE_BYTES + 1)
    if len(contents) > SOUND_ALIKES_MAX_FILE_BYTES:
        raise ValueError("the sound-alike file exceeds its byte bound")
    lines, body = _split(contents)
    # The file on disk must still be the one its configuration identity names.
    if parse_sound_alikes_header(lines, description="sound-alikes") != header:
        raise ValueError("the header changed after configuration load")
    if sha256(body).hexdigest() != header.body:
        raise ValueError("the body does not match its header digest; regenerate the file")
    text = body.decode("utf-8")
    if text and not text.endswith("\n"):
        raise ValueError("the body must end with a line break")
    entries: dict[str, str] = {}
    count = 0
    for number, line in enumerate(text.split("\n")[:-1], start=len(lines) + 1):
        if _ENTRY_RE.fullmatch(line) is None:
            raise ValueError(f"line {number} is not a sound-alike entry")
        word, _, rest = line.partition(" ")
        if word in entries:
            raise ValueError(f"line {number}: duplicate heard word {word!r}")
        entries[word] = rest
        count += rest.count(" ") + 1
    if len(entries) != header.words or count != header.entries:
        raise ValueError("the body's word and entry counts differ from its header")
    return entries


def load_sound_alikes(path: Path) -> SoundAlikes:
    """A list with its header read and its body left for first use."""

    return SoundAlikes(read_sound_alikes_header(path), path)


def locate_default_sound_alikes(locale: str = "en-US") -> Path:
    return locate_shipped_word_list(sound_alikes_path(locale))


# Cached on the file's identity, as the word frequencies are, so a parsed body
# survives every configuration reload that names the same file.
_DEFAULT_CACHE: dict[str, tuple[int, int, SoundAlikes]] = {}


def load_default_sound_alikes(locale: str = "en-US") -> SoundAlikes | None:
    """The locale's shipped list (header read), or None when the locale has none."""

    try:
        path = locate_default_sound_alikes(locale)
    except FileNotFoundError:
        return None
    stat = path.stat()
    key = str(path.resolve())
    cached = _DEFAULT_CACHE.get(key)
    if cached is None or cached[:2] != (stat.st_mtime_ns, stat.st_size):
        cached = (stat.st_mtime_ns, stat.st_size, load_sound_alikes(path))
        _DEFAULT_CACHE[key] = cached
    return cached[2]


__all__ = [
    "SOUND_ALIKES_SCHEMA_VERSION",
    "SoundAlike",
    "SoundAlikes",
    "SoundAlikesHeader",
    "SoundAlikesLoadError",
    "load_default_sound_alikes",
    "load_sound_alikes",
    "locate_default_sound_alikes",
    "parse_sound_alikes_header",
    "read_sound_alikes_header",
    "sound_alike_exclusions_path",
    "sound_alikes_path",
]
