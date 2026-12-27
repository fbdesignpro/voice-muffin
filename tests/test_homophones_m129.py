# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Catalog validation, semantic identity, resource ceilings and discovery."""

import string
from dataclasses import replace
from itertools import product
from pathlib import PurePosixPath

import pytest

from voice_muffin.core.config import load_config_text
from voice_muffin.transcription import homophones as module
from voice_muffin.transcription.homophones import (
    HOMOPHONE_MAX_FILE_BYTES,
    HOMOPHONE_MAX_MEMBERS,
    HOMOPHONE_MAX_SETS,
    HOMOPHONE_MAX_WORD_CHARS,
    HomophoneCatalog,
    homophone_catalog_from_data,
    load_default_homophone_catalog,
    load_homophone_catalog,
)


def test_semantic_identity_target_ids_and_config_generation():
    first = HomophoneCatalog((("right", "write"), ("principal", "principle")))
    second = HomophoneCatalog((("principle", "principal"), ("write", "right")))
    assert first.semantic_digest == second.semantic_digest
    assert first.target_id("write") == second.target_id("WRITE")
    assert first.target_id("write") != first.target_id("right")
    larger = HomophoneCatalog(first.sets + (("hear", "here"),))
    assert first.target_id("right") == larger.target_id("right")
    config = replace(load_config_text(""), homophone_catalog=first)
    assert replace(config, homophone_catalog=second).configuration_generation == config.configuration_generation
    assert replace(config, homophone_catalog=larger).configuration_generation != config.configuration_generation
    with pytest.raises(TypeError):
        first.lookup["right"] = ("wrong",)
    with pytest.raises(TypeError):
        replace(config, homophone_catalog=None)


_BAD_GROUPS = [
    [[]], [["alone"]], [["a", 1]], [["right", "RIGHT"]],
    [["right", "write"], ["write", "rite"]], [[" padded", "word"]],
    [["two words", "word"]], [["word!", "other"]], [["a\nb", "other"]],
]


@pytest.mark.parametrize("raw", [
    {}, [], {"schema_version": 1, "locale": "en-US", "sets": [], "variants": [], "extra": 1},
    # M132B: `variants` is required, even when empty.
    {"schema_version": 1, "locale": "en-US", "sets": []},
    {"schema_version": True, "locale": "en-US", "sets": [], "variants": []},
    {"schema_version": 2, "locale": "en-US", "sets": [], "variants": []},
    {"schema_version": 1, "locale": "french", "sets": [], "variants": []},
    {"schema_version": 1, "locale": "en-US", "sets": "words", "variants": []},
    {"schema_version": 1, "locale": "en-US", "sets": [], "variants": "words"},
    # Both lists are held to the same member rules.
    *({"schema_version": 1, "locale": "en-US", "sets": groups, "variants": []} for groups in _BAD_GROUPS),
    *({"schema_version": 1, "locale": "en-US", "sets": [], "variants": groups} for groups in _BAD_GROUPS),
])
def test_strict_data(raw):
    with pytest.raises((ValueError, TypeError)):
        homophone_catalog_from_data(raw)


def test_loader_duplicate_keys_comments_and_file_limit(tmp_path):
    path = tmp_path / "catalog.yaml"
    text = "schema_version: 1\nlocale: en-US\nsets: [[right, write]]\nvariants: []\n"
    path.write_text(text, encoding="utf-8")
    expected = load_homophone_catalog(path)
    path.write_text("# comment\n" + text, encoding="utf-8")
    assert load_homophone_catalog(path) == expected
    path.write_text(text + "locale: en-US\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_homophone_catalog(path)
    payload = text.encode() + b"#" + b" " * (HOMOPHONE_MAX_FILE_BYTES - len(text.encode()) - 1)
    path.write_bytes(payload)
    assert load_homophone_catalog(path) == expected
    path.write_bytes(payload + b" ")
    with pytest.raises(ValueError, match="byte bound"):
        load_homophone_catalog(path)


def test_catalog_resource_bounds():
    words = ["".join(chars) for chars in product(string.ascii_lowercase, repeat=3)]
    groups = tuple(tuple(words[i:i + 2]) for i in range(0, HOMOPHONE_MAX_SETS * 2, 2))
    assert len(HomophoneCatalog(groups).sets) == HOMOPHONE_MAX_SETS
    with pytest.raises(ValueError, match="bounded"):
        HomophoneCatalog(groups + (("extra", "extras"),))
    HomophoneCatalog((tuple(words[:HOMOPHONE_MAX_MEMBERS]),))
    with pytest.raises(ValueError, match="members"):
        HomophoneCatalog((tuple(words[:HOMOPHONE_MAX_MEMBERS + 1]),))
    HomophoneCatalog((("a" * HOMOPHONE_MAX_WORD_CHARS, "b"),))
    with pytest.raises(ValueError, match="bounded lexical"):
        HomophoneCatalog((("a" * (HOMOPHONE_MAX_WORD_CHARS + 1), "b"),))


def test_installed_discovery(monkeypatch, tmp_path):
    catalog = load_default_homophone_catalog()
    source = module.locate_default_homophone_catalog().read_bytes()
    installed = tmp_path / "prefix" / module.homophone_catalog_path("en-US")
    installed.parent.mkdir(parents=True)
    installed.write_bytes(source)
    manifest = PurePosixPath("../../../" + module.homophone_catalog_path("en-US").as_posix())

    class Distribution:
        files = (manifest,)

        def locate_file(self, path):
            return installed if path == manifest else tmp_path / "missing"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "__file__", str(tmp_path / "lib" / "voice_muffin" / "transcription" / "homophones.py"))
    monkeypatch.setattr(module, "distribution", lambda name: Distribution())
    assert load_default_homophone_catalog() == catalog
    assert module.locate_default_homophone_catalog() == installed
