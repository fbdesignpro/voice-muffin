# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Remembered switch names and immutable, disk-free switch resolution.

The file that keeps them is `voice_muffin.applications.store.ApplicationStore`.
"""

from __future__ import annotations

import ntpath
from dataclasses import dataclass

from voice_muffin.context.model import WindowInfo
from voice_muffin.recognition.spoken_forms import tokenize_context_text
from voice_muffin.recognition.window_vocabulary import window_recognition_terms


def application_phrase(text: str) -> str:
    return " ".join(tokenize_context_text(text))


@dataclass(frozen=True)
class ApplicationPreference:
    phrase: str
    executable: str
    title: str
    app_name: str

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) for value in (
            self.phrase, self.executable, self.title, self.app_name,
        )):
            raise ValueError("application preference fields must be text")
        if not self.phrase or self.phrase != application_phrase(self.phrase):
            raise ValueError("application phrase must be nonempty and normalized")
        if not ntpath.isabs(self.executable):
            raise ValueError("application executable must be an absolute path")


@dataclass(frozen=True)
class ApplicationPreferenceSnapshot:
    entries: tuple[ApplicationPreference, ...] = ()
    available: bool = True

    def find(self, text: str) -> ApplicationPreference | None:
        phrase = application_phrase(text)
        return next((entry for entry in self.entries if entry.phrase == phrase), None)

    @property
    def words(self) -> tuple[str, ...]:
        return tuple(sorted({word for entry in self.entries for word in entry.phrase.split()}))


@dataclass(frozen=True)
class ApplicationResolution:
    window: WindowInfo | None
    stage: str
    count: int
    reason: str
    preference: ApplicationPreference

    @property
    def details(self) -> str:
        return (f"preference={self.preference.phrase!r} stage={self.stage} "
                f"candidates={self.count} reason={self.reason} "
                f"fallback={'ordinary' if self.window is None else 'none'} "
                f"executable={self.preference.executable!r} saved_title={self.preference.title!r}")


def resolve_application(
    preference: ApplicationPreference, windows: tuple[WindowInfo, ...],
) -> ApplicationResolution:
    """Find a unique preferred window; the caller handles ordinary switching otherwise."""
    eligible = tuple(window for window in windows
                     if window.is_visible and (window.title.strip() or window.app_name.strip()))
    executable = ntpath.normcase(ntpath.normpath(preference.executable))
    matches = tuple(window for window in eligible if window.app_id and
                    ntpath.normcase(ntpath.normpath(window.app_id)) == executable)
    if len(matches) == 1:
        return ApplicationResolution(matches[0], "executable", 1, "resolved", preference)
    pool = matches or eligible
    exact = tuple(window for window in pool
                  if preference.title and window.title.casefold() == preference.title.casefold())
    if exact:
        return ApplicationResolution(exact[0] if len(exact) == 1 else None,
                                     "exact_title", len(exact),
                                     "resolved" if len(exact) == 1 else "ambiguous", preference)
    keywords = tuple(window for window in pool if all(
        any(term.startswith(word) for term in window_recognition_terms(window).title_tokens)
        for word in preference.phrase.split()
    ))
    return ApplicationResolution(keywords[0] if len(keywords) == 1 else None,
                                 "title_keywords", len(keywords),
                                 "resolved" if len(keywords) == 1 else
                                 "ambiguous" if keywords else "not_found", preference)
