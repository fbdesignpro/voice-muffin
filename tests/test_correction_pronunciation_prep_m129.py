# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import replace

import pytest

from tests.test_correction_candidates_m129 import choices
from tests.test_lexicon_matcher_m127 import entry
from tests.test_lexicon_rendering_m128 import lexicon_of
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations, prepare_pronunciations
from voice_muffin.phonetics.pronunciation import PronunciationService


class Provider:
    identity = "before-init"

    def __init__(self):
        self.calls = []

    def pronounce(self, words):
        self.calls.append(tuple(words))
        self.identity = "after-init"
        return tuple(tuple(word) if word != "empty" else () for word in words)


def test_deduplicates_batches_and_uses_service_cache_and_lazy_identity():
    provider = Provider()
    service = PronunciationService(provider=provider)
    result = prepare_pronunciations("Write write PRINCIPLE empty", service)
    assert result.status == "ok"
    assert result.identity == "after-init"
    assert result.phones["empty"] == ()
    assert provider.calls == [("write", "principle", "empty")]
    prepare_pronunciations("write here", service)
    assert provider.calls[-1] == ("here",)


def test_failure_and_malformed_batch():
    provider = Provider()
    provider.pronounce = lambda words: ()
    service = PronunciationService(provider=provider)
    result = prepare_pronunciations("write", service)
    assert result.status == "provider_unavailable"
    assert result.phones == {}
    assert "batch length" in result.detail


@pytest.mark.parametrize("status", ["provider_unavailable", "deadline_exceeded", "worker_busy", "worker_stalled"])
def test_each_failure_degrades_to_exact_and_catalog(status):
    prepared = PreparedPronunciations(status=status)
    result = choices("write", pronunciations=prepared)
    assert result.pronunciation_status == status
    assert result.candidates[0].applied_text == "right"
    with pytest.raises(ValueError, match="no phones"):
        PreparedPronunciations({"write": ("x",)}, "provider", status=status)


def test_caller_mapping_is_copied_and_casefolded():
    mapping = {"WRITE": ["w"]}
    prepared = PreparedPronunciations(mapping, "provider")
    mapping["WRITE"].append("x")
    mapping["extra"] = ["y"]
    assert prepared.phones == {"write": ("w",)}
    with pytest.raises(TypeError):
        prepared.phones["write"] = ("x",)


def test_compatible_fuzzy_route_only_and_no_engine_provider_calls(monkeypatch):
    target = entry("target", "Kubernetes", ("cooper netties", "abcde"))
    target = replace(target, pronunciations=tuple(replace(p, identity="provider") if p.phones else p for p in target.pronunciations))
    monkeypatch.setattr(PronunciationService, "pronounce", lambda *args: pytest.fail("engine called provider"))
    prepared = PreparedPronunciations({"different": tuple("abcde")}, "provider")
    assert choices("different", snapshot=lexicon_of(target), pronunciations=prepared).candidates
    assert not choices("different", snapshot=lexicon_of(target), pronunciations=replace(prepared, identity="stale")).candidates
