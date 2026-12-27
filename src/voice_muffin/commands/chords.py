# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import cast

from voice_muffin.commands.model import Chord, KeyDirection, KeySegment, ModifierName
from voice_muffin.number_parsing import canonicalize_integer_homophone
from voice_muffin.spoken_letters import parse_spoken_letter, spoken_letter_vocabulary

_MODIFIER_PREFIXES: dict[str, ModifierName] = {
    "c": "ctrl",
    "s": "shift",
    "a": "alt",
    "w": "win",
}

_MODIFIER_ORDER: tuple[ModifierName, ...] = ("ctrl", "shift", "alt", "win")
_MODIFIER_KEYS: frozenset[str] = frozenset(_MODIFIER_ORDER)

_CANONICAL_KEYS: frozenset[str] = frozenset(
    {
        *[chr(code) for code in range(ord("a"), ord("z") + 1)],
        *[str(value) for value in range(10)],
        *[f"f{value}" for value in range(1, 25)],
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "pgup",
        "pgdown",
        "enter",
        "tab",
        "space",
        "backspace",
        "del",
        "escape",
        "ctrl",
        "shift",
        "alt",
        "win",
        *[f"np{value}" for value in range(10)],
        "npadd",
        "npsub",
        "quote",
        "lbracket",
        "rbracket",
        "comma",
        "period",
        "slash",
        "minus",
        "equal",
    }
)

_KEY_ALIASES: dict[str, str] = {
    "delete": "del",
    "pgdn": "pgdown",
    "pagedown": "pgdown",
    "page_down": "pgdown",
    "page-down": "pgdown",
    "pageup": "pgup",
    "page_up": "pgup",
    "page-up": "pgup",
    "esc": "escape",
    "return": "enter",
    "bksp": "backspace",
    "back": "backspace",
    "numpadadd": "npadd",
    "numadd": "npadd",
    "numpadplus": "npadd",
    "numplus": "npadd",
    "numpadsub": "npsub",
    "numsub": "npsub",
    "numpadminus": "npsub",
    "numminus": "npsub",
    "apostrophe": "quote",
    "singlequote": "quote",
    "leftbracket": "lbracket",
    "openbracket": "lbracket",
    "rightbracket": "rbracket",
    "closebracket": "rbracket",
    "dot": "period",
    "fullstop": "period",
    "equals": "equal",
    "plus": "npadd",
    "sub": "npsub",
}

for _value in range(10):
    _KEY_ALIASES[f"numpad{_value}"] = f"np{_value}"
    _KEY_ALIASES[f"num{_value}"] = f"np{_value}"


_SPOKEN_MODIFIERS: dict[str, ModifierName] = {
    "control": "ctrl",
    "ctrl": "ctrl",
    "shift": "shift",
    "alt": "alt",
    "windows": "win",
    "window": "win",
    "win": "win",
}

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_FUNCTION_WORDS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty one": 21,
    "twenty two": 22,
    "twenty three": 23,
    "twenty four": 24,
}

_SPOKEN_KEYS: dict[tuple[str, ...], str] = {
    ("zed",): "z",
    ("enter",): "enter",
    ("return",): "enter",
    ("tab",): "tab",
    ("escape",): "escape",
    ("esc",): "escape",
    ("space",): "space",
    ("space", "bar"): "space",
    ("spacebar",): "space",
    ("delete",): "del",
    ("back",): "backspace",  # The default Vosk model lacks the "backspace" token.
    ("home",): "home",
    ("end",): "end",
    ("page", "up"): "pgup",
    ("page", "down"): "pgdown",
    ("up",): "up",
    ("down",): "down",
    ("left",): "left",
    ("right",): "right",
    ("up", "arrow"): "up",
    ("down", "arrow"): "down",
    ("left", "arrow"): "left",
    ("right", "arrow"): "right",
    ("arrow", "up"): "up",
    ("arrow", "down"): "down",
    ("arrow", "left"): "left",
    ("arrow", "right"): "right",
}

for _word, _digit in _DIGIT_WORDS.items():
    _SPOKEN_KEYS[(_word,)] = _digit

# The default Vosk model recognizes number words, not raw "1"..."24" grammar tokens.
for _word, _number in _FUNCTION_WORDS.items():
    _SPOKEN_KEYS[("f", *_word.split())] = f"f{_number}"

# Numeric renderings are accepted from ASR but are not Vosk grammar words.
_NUMERIC_KEY_TEXT: dict[tuple[str, ...], str] = {
    **{(digit,): digit for digit in _DIGIT_WORDS.values()},
    **{("f", str(number)): f"f{number}" for number in _FUNCTION_WORDS.values()},
    **{(f"f{number}",): f"f{number}" for number in _FUNCTION_WORDS.values()},
}
_MAX_SPOKEN_KEY_TOKENS = max(len(phrase) for phrase in _SPOKEN_KEYS)


@dataclass(frozen=True)
class SpokenChordReading:
    chord: Chord
    canonical_tokens: tuple[str, ...]

    @property
    def tokens_consumed(self) -> int:
        return len(self.canonical_tokens)


def parse_chord(text: str) -> KeySegment:
    """Parse one Dragonfly-style chord/key segment."""
    raw = text.strip().casefold()
    if not raw:
        raise ValueError("Chord segment cannot be empty")

    segment_text, interval_ms = _split_interval(raw)
    base_text, direction, repeat = _split_suffix(segment_text)
    chord = _parse_chord_base(base_text)

    if direction != "tap" and (chord.mods or chord.key not in _MODIFIER_KEYS):
        raise ValueError("Modifier hold/release is only legal on ctrl, shift, alt, or win")

    return KeySegment(chord=chord, repeat=repeat, interval_ms=interval_ms, direction=direction)


def parse_key_sequence(text: str) -> tuple[KeySegment, ...]:
    segments = [segment.strip() for segment in text.split(",")]
    if not segments or any(not segment for segment in segments):
        raise ValueError("Key sequence contains an empty segment")
    return tuple(parse_chord(segment) for segment in segments)


def parse_spoken_chord(tokens: Sequence[str] | str) -> SpokenChordReading | None:
    """Parse a leading spoken key chord, retaining any number-word repairs."""
    normalized = _normalize_spoken_tokens(tokens)
    if not normalized:
        return None

    index = 0
    mods: set[ModifierName] = set()
    while index < len(normalized):
        mod = _SPOKEN_MODIFIERS.get(normalized[index])
        if mod is None:
            break
        mods.add(mod)
        index += 1

    key_match = _match_spoken_key(normalized[index:])
    if key_match is None:
        return None

    key, canonical_key_tokens = key_match
    return SpokenChordReading(
        chord=Chord(key=key, mods=frozenset(mods)),
        canonical_tokens=(*normalized[:index], *canonical_key_tokens),
    )


def resolve_spoken_chord(phrase: str) -> Chord:
    tokens = _normalize_spoken_tokens(phrase)
    parsed = parse_spoken_chord(tokens)
    if parsed is None:
        raise ValueError(f"Could not resolve spoken key chord: {phrase!r}")

    consumed = parsed.tokens_consumed
    if consumed != len(tokens):
        remainder = " ".join(tokens[consumed:])
        raise ValueError(f"Unexpected trailing spoken key tokens: {remainder!r}")
    return parsed.chord


def format_chord(chord: Chord) -> str:
    prefix = "".join(_modifier_prefix(mod) for mod in _MODIFIER_ORDER if mod in chord.mods)
    if prefix:
        return f"{prefix}-{chord.key}"
    return chord.key


def spoken_key_chord_vocabulary(
    allowed_keys: Collection[str] | None = None,
    allowed_modifiers: Collection[ModifierName] | None = None,
) -> tuple[str, ...]:
    """Return the spoken words a key_chord slot can consume under its restrictions."""

    words: set[str] = {
        word
        for word, modifier in _SPOKEN_MODIFIERS.items()
        if allowed_modifiers is None or modifier in allowed_modifiers
    }
    words.update(spoken_letter_vocabulary(allowed_keys))
    for phrase, key in _SPOKEN_KEYS.items():
        if allowed_keys is None or key in allowed_keys:
            words.update(phrase)
    return tuple(sorted(words))


def canonical_key_name(text: str) -> str:
    normalized = text.strip().casefold()
    if not normalized:
        raise ValueError("Key name cannot be empty")

    key = _KEY_ALIASES.get(normalized, normalized)
    if key in _CANONICAL_KEYS:
        return key
    raise ValueError(f"Unknown key name: {text!r}")


def _split_interval(text: str) -> tuple[str, int | None]:
    if "/" not in text:
        return text, None

    base, interval_text = text.rsplit("/", 1)
    if not interval_text.endswith("ms"):
        raise ValueError("Key timing must use an explicit ms suffix, e.g. /50ms")

    value_text = interval_text.removesuffix("ms")
    if not value_text.isdecimal():
        raise ValueError(f"Invalid key timing: {interval_text!r}")
    return base, int(value_text)


def _split_suffix(text: str) -> tuple[str, KeyDirection, int | str | None]:
    if ":" not in text:
        return text, "tap", None

    base, suffix = text.rsplit(":", 1)
    if suffix in {"down", "up"}:
        return base, cast(KeyDirection, suffix), None
    if suffix.isdecimal():
        return base, "tap", int(suffix)
    if suffix.startswith("{") and suffix.endswith("}") and len(suffix) > 2:
        return base, "tap", suffix

    raise ValueError(f"Invalid chord suffix: {suffix!r}")


def _parse_chord_base(text: str) -> Chord:
    if "-" not in text:
        return Chord(key=canonical_key_name(text))

    prefix, key_text = text.split("-", 1)
    if not prefix:
        raise ValueError("Chord modifier prefix cannot be empty")
    if not key_text:
        raise ValueError("Chord key cannot be empty")

    mods: set[ModifierName] = set()
    for letter in prefix:
        mod = _MODIFIER_PREFIXES.get(letter)
        if mod is None:
            raise ValueError(f"Unknown chord modifier prefix: {letter!r}")
        mods.add(mod)

    return Chord(key=canonical_key_name(key_text), mods=frozenset(mods))


def _normalize_spoken_tokens(tokens: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(tokens, str):
        return tuple(part.casefold() for part in tokens.split() if part)
    return tuple(token.casefold() for token in tokens)


def _match_spoken_key(tokens: Sequence[str]) -> tuple[str, tuple[str, ...]] | None:
    # Function-key phrases such as "f one" must win over the shared bare "f".
    limit = min(len(tokens), _MAX_SPOKEN_KEY_TOKENS)
    for size in range(limit, 0, -1):
        phrase = tuple(tokens[:size])
        key = _SPOKEN_KEYS.get(phrase) or _NUMERIC_KEY_TEXT.get(phrase)
        if key is not None:
            return key, phrase
        # Repair only the number in a digit/function-key phrase; leave letters
        # (notably "o") and the command-bias vocabulary unchanged.
        if size == 1 or phrase[0] == "f":
            canonical = (*phrase[:-1], canonicalize_integer_homophone(phrase[-1]))
            key = _SPOKEN_KEYS.get(canonical)
            if key is not None:
                return key, canonical
    letter = parse_spoken_letter(tokens)
    if letter is None:
        return None
    return letter[0], tuple(tokens[:letter[1]])


def _modifier_prefix(mod: ModifierName) -> str:
    for prefix, modifier in _MODIFIER_PREFIXES.items():
        if modifier == mod:
            return prefix
    raise ValueError(f"Unknown modifier: {mod}")
