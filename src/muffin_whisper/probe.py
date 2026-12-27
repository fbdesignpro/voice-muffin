# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exact ordered-word check used only for the fixed speech test."""

import unicodedata

EXPECTED = "The quick brown fox jumps over the lazy dog"
SHA256 = "3be618cf80cf0bf6fdd7d7ad16fb398ffd8eac520bf3e377b7599e4b0358111f"
SIZE = 104272


def words(text: str) -> list[str]:
    result = []
    for token in text.casefold().split():
        start, end = 0, len(token)
        while start < end and unicodedata.category(token[start]).startswith("P"):
            start += 1
        while end > start and unicodedata.category(token[end-1]).startswith("P"):
            end -= 1
        if start < end:
            result.append(token[start:end])
    return result
