# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shipped word lists the phonetic matcher consults.

The common-word list answers one question: is every word the recognizer heard
an ordinary English word? A custom vocabulary entry that matches ordinary
speech must not silently rewrite it, so the scoring formula charges
`common_word_penalty` against such a span and the match is offered rather than
applied. Since M132B that list is not a file of its own: it is the words of
the per-locale frequency list (`word_frequencies`) at or above
`[lexicon.scoring] common_word_min_count`.

The learned-correction stop list (M132) is a shipped file in the `WordList`
format, so the parsing, bounds, identity, and discovery rules live in one
generic `WordList` rather than being written twice. Its membership is exact
(`WordList.words`); the English contraction derivation in `__contains__` is a
common-word rule only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from voice_muffin.transcription.replacements import reject_noninline_characters

DEFAULT_STOPWORDS_PATH = Path("config/transcription/stopwords.en-US.txt")

WORD_LIST_SCHEMA_VERSION = 1
# Bounds the worst-case load and the per-utterance membership set. The shipped
# frequency list holds roughly 47,000 words, so this leaves generous headroom
# without admitting a full spelling dictionary by accident.
WORD_LIST_MAX_ENTRIES = 262_144
WORD_LIST_MAX_WORD_CHARS = 64

_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
_DIRECTIVE_RE = re.compile(r"^#\s*([a-z_]+)\s*:\s*(\S+)\s*$")
# Whitespace other than the joining newline, or any character in the Unicode
# categories Cc, Zl, and Zp. See `_validate_words`.
_BULK_INVALID_RE = re.compile(r"[^\S\n]|[\x00-\x09\x0b-\x1f\x7f-\x9f\u2028\u2029]")
# `lexical_words` joins a word across an ASCII or a typographic (U+2019)
# apostrophe, so both spellings of "can't" must be the same word here.
_TYPOGRAPHIC_APOSTROPHE = "\u2019"
_APOSTROPHE_FOLD = str.maketrans({_TYPOGRAPHIC_APOSTROPHE: "'"})


def fold_word(value: str) -> str:
    """The form list entries are stored and looked up in: case-folded, ASCII apostrophe."""

    return value.casefold().translate(_APOSTROPHE_FOLD)


def is_folded(value: str) -> bool:
    """Whether `fold_word(value) == value`, without translating a whole word list to find out."""

    return _TYPOGRAPHIC_APOSTROPHE not in value and value.casefold() == value


@dataclass(frozen=True)
class WordList:
    """An immutable, identified set of case-folded words."""

    locale: str
    words: frozenset[str] = frozenset()
    schema_version: int = WORD_LIST_SCHEMA_VERSION
    semantic_digest: str = field(init=False, default="")

    def __post_init__(self) -> None:
        if not isinstance(self.locale, str) or _LOCALE_RE.fullmatch(self.locale) is None:
            raise ValueError("word list locale is invalid")
        if type(self.schema_version) is not int:
            raise TypeError("word list schema_version must be an integer")
        if self.schema_version != WORD_LIST_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported word list schema version: {self.schema_version}"
            )
        if not isinstance(self.words, frozenset):
            raise TypeError("word list words must be a frozenset")
        if len(self.words) > WORD_LIST_MAX_ENTRIES:
            raise ValueError("word list exceeds the entry bound")
        _validate_words(self.words)
        object.__setattr__(self, "semantic_digest", _digest(self))

    def __contains__(self, value: object) -> bool:
        if not isinstance(value, str):
            return False
        folded = fold_word(value)
        if folded in self.words:
            return True
        if "'" not in folded or not self.derives_english_forms:
            return False
        # English contractions and possessives are exactly as ordinary as the
        # word they are built on, so "it's", "dog's", and "we've" need not be
        # listed one by one; the frequency source counts no contraction at all.
        base = folded.split("'", 1)[0]
        if base and base in self.words:
            return True
        # A negation splits inside its base word: "does" + "n't".
        return folded.endswith("n't") and folded[:-3] in self.words

    def __len__(self) -> int:
        return len(self.words)

    @property
    def is_empty(self) -> bool:
        return not self.words

    @property
    def derives_english_forms(self) -> bool:
        """Contraction and possessive rules are English morphology, so only English lists apply them."""

        return self.locale.casefold().startswith("en")

    def covers_every_word(self, values: tuple[str, ...]) -> bool:
        """True only for a nonempty run in which every token is an ordinary word.

        An empty run is not evidence of ordinariness, so it never trips the guard.
        """

        return bool(values) and all(value in self for value in values)


def _validate_words(words: frozenset[str]) -> None:
    """Check the whole list in one pass, and only walk it to name a bad word.

    The shipped list holds tens of thousands of words and is validated on every
    `AppConfig` construction, so the happy path must not do a Unicode category
    lookup per character. `_BULK_INVALID_RE` covers exactly the categories
    `reject_noninline_characters` rejects — Cc is U+0000-U+001F and
    U+007F-U+009F, Zl is U+2028, Zp is U+2029 — plus any whitespace other than
    the separator this joins on.
    """

    if not words:
        return
    joined = "\n".join(words)
    if (
        _BULK_INVALID_RE.search(joined) is None
        and is_folded(joined)
        and max(map(len, words)) <= WORD_LIST_MAX_WORD_CHARS
    ):
        return
    for word in words:
        _validate_word(word)


def _validate_word(word: str) -> None:
    if not isinstance(word, str) or not word:
        raise ValueError("a word list entry must be a nonempty string")
    if len(word) > WORD_LIST_MAX_WORD_CHARS:
        raise ValueError(f"word list entry exceeds the character bound: {word!r}")
    if word.split() != [word]:
        raise ValueError(
            f"a word list entry must be one whitespace-free token: {word!r}"
        )
    # Lookups are folded, so a stored word that is not already in folded form
    # (case-folded, ASCII apostrophe) could never be found.
    if fold_word(word) != word:
        raise ValueError(
            f"word list entries must be case-folded with ASCII apostrophes: {word!r}"
        )
    reject_noninline_characters(word, "word list entry")


def _digest(value: WordList) -> str:
    canonical = {
        "schema_version": value.schema_version,
        "locale": value.locale,
        "words": sorted(value.words),
    }
    encoded = json.dumps(
        canonical, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return sha256(b"voice-muffin.lexicon.word-list.v1\0" + encoded).hexdigest()


def read_list_entries(
    text: str,
    *,
    description: str,
    entry: str = "a word",
    entries: str = "the words",
    blank_after_entries: bool = True,
) -> tuple[str, int, list[str], list[int]]:
    """Split a shipped list into its locale, schema version, entry lines and their line numbers.

    Shared by the word-list and word-frequency parsers, which differ only in
    what one entry line holds. `entry` and `entries` word the error messages.
    """

    if text.startswith("\ufeff"):
        # A BOM would ride into the first directive and break the header parse.
        raise ValueError(f"{description} must be UTF-8 without a byte-order mark")
    directives: dict[str, str] = {}
    lines: list[str] = []
    numbers: list[int] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            if lines and not blank_after_entries:
                raise ValueError(
                    f"{description} line {number}: a blank line may not follow {entries}"
                )
            continue
        if line.startswith("#"):
            if lines:
                # Directives describe the whole file; one appearing after the
                # entries would silently apply to entries already parsed.
                raise ValueError(
                    f"{description} line {number}: a comment may not follow {entries}"
                )
            match = _DIRECTIVE_RE.fullmatch(line)
            if match is not None:
                key, value = match.group(1), match.group(2)
                if key in {"schema_version", "locale"}:
                    if key in directives:
                        raise ValueError(
                            f"{description} line {number}: duplicate {key} directive"
                        )
                    directives[key] = value
            continue
        if line != raw:
            raise ValueError(
                f"{description} line {number}: {entry} must not be padded with whitespace"
            )
        lines.append(line)
        numbers.append(number)
    for key in ("schema_version", "locale"):
        if key not in directives:
            raise ValueError(f"{description} is missing its {key} directive")
    try:
        schema_version = int(directives["schema_version"])
    except ValueError as exc:
        raise ValueError(f"{description} schema_version must be an integer") from exc
    return directives["locale"], schema_version, lines, numbers


def parse_word_list(text: str, *, description: str = "word list") -> WordList:
    """Read the shipped plain-text format: a `# key: value` header, then one word per line."""

    # Word validation is deferred to WordList, which checks the whole list in
    # one pass; the line numbers are kept so a failure can still be attributed
    # to its line.
    locale, schema_version, words, numbers = read_list_entries(
        text, description=description
    )
    seen: set[str] = set()
    for word in words:
        if word in seen:
            raise ValueError(f"{description} contains a duplicate word: {word!r}")
        seen.add(word)
    try:
        return WordList(
            locale=locale,
            words=frozenset(words),
            schema_version=schema_version,
        )
    except ValueError as exc:
        for number, word in zip(numbers, words, strict=True):
            try:
                _validate_word(word)
            except ValueError as word_error:
                raise ValueError(
                    f"{description} line {number}: {word_error}"
                ) from word_error
        raise ValueError(f"{description}: {exc}") from exc


def load_word_list(path: Path, *, description: str = "word list") -> WordList:
    return parse_word_list(
        path.read_text(encoding="utf-8"), description=f"{description} {path}"
    )


def locate_shipped_word_list(relative: Path) -> Path:
    """Find a shipped list in the working tree, the source tree, or the install.

    The same three-step search `locate_default_replacement_catalog` uses: wheel
    data files land beside the interpreter prefix rather than inside the package.
    """

    if relative.is_file():
        return relative
    source_path = Path(__file__).resolve().parents[3] / relative
    if source_path.is_file():
        return source_path
    installed = _locate_installed(relative)
    if installed is not None:
        return installed
    raise FileNotFoundError(
        f"Shipped word list not found in source or installed data: {relative}"
    )


def _locate_installed(relative: Path) -> Path | None:
    try:
        installed_distribution = distribution("voice-muffin")
    except PackageNotFoundError:
        return None
    direct = Path(str(installed_distribution.locate_file(relative.as_posix())))
    if direct.is_file():
        return direct
    expected_parts = relative.parts
    for installed_file in installed_distribution.files or ():
        if installed_file.parts[-len(expected_parts) :] != expected_parts:
            continue
        candidate = Path(str(installed_distribution.locate_file(installed_file)))
        if candidate.is_file():
            return candidate
    return None


def locate_default_stopwords() -> Path:
    return locate_shipped_word_list(DEFAULT_STOPWORDS_PATH)


_STOPWORDS_CACHE: dict[tuple[str, int, int], WordList] = {}


def load_default_stopwords() -> WordList:
    """The shipped learned-correction stop list, cached by file identity like word frequencies."""

    path = locate_default_stopwords()
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _STOPWORDS_CACHE.get(key)
    if cached is None:
        cached = load_word_list(path, description="stop words")
        _STOPWORDS_CACHE.clear()
        _STOPWORDS_CACHE[key] = cached
    return cached


def empty_word_list(locale: str = "en-US") -> WordList:
    """The list a disabled or unavailable guard works from; it matches nothing."""

    return WordList(locale=locale)


__all__ = [
    "DEFAULT_STOPWORDS_PATH",
    "WORD_LIST_MAX_ENTRIES",
    "WORD_LIST_MAX_WORD_CHARS",
    "WORD_LIST_SCHEMA_VERSION",
    "WordList",
    "empty_word_list",
    "fold_word",
    "is_folded",
    "load_default_stopwords",
    "load_word_list",
    "locate_default_stopwords",
    "locate_shipped_word_list",
    "parse_word_list",
    "read_list_entries",
]
