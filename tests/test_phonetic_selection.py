# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import os
import threading
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Self

import pytest

from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import DictationContinuityLease, ResolvedTextTarget
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.commands.slots import SlotResolutionFailure, TextSlotResolver
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    DocumentContext,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import load_config
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.matching import lexical_words
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService, native_root
from voice_muffin.recognition.arbitration import Phase3CandidateArbitrator
from voice_muffin.recognition.model import RecognitionCandidate
from voice_muffin.runtime.events import TextTargetResolutionObserved
from voice_muffin.runtime.text_target_diagnostics import text_target_diagnostic_fields


class FakePronunciations:
    identity = "fixture"

    def __init__(self, words: dict[str, Phones] | None = None) -> None:
        self.words = {"right": ("r", "ai", "t"), "write": ("r", "ai", "t"),
                      "rite": ("r", "ai", "t"), **(words or {})}
        self.calls: list[tuple[str, ...]] = []

    def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]:
        self.calls.append(tuple(words))
        return tuple(self.words.get(word, (f"unique:{word}",)) for word in words)


def snapshot(before: str = "", after: str = "", **kwargs) -> ContextSnapshot:
    ref = WindowRef("test", "editor")
    return ContextSnapshot(
        windows=WindowCatalog(active_window=ref, windows=(WindowInfo(ref, is_active=True),)),
        focus=FocusContext(is_editable=True),
        selection=SelectionContext(is_collapsed=True, text=""),
        surrounding_text=SurroundingTextContext(before=before, after=after, **kwargs),
    )


def lookup(text: str, context: ContextSnapshot, config: PhoneticsConfig | None = None,
           words: dict[str, Phones] | None = None):
    service = PronunciationService(config, FakePronunciations(words))
    resolver = TextSlotResolver()
    _, evidence = resolver.resolve_with_diagnostics(tuple(text.split()), context)
    return resolver.resolve_phonetic(tuple(text.split()), context, service, evidence)


@pytest.mark.parametrize("spoken", ["select right", "select text right", "cursor before right",
                                    "cursor at right", "insert at right", "insert before right",
                                    "cursor after right", "insert after right"])
def test_all_aliases_resolve_actual_spelling_and_exact_still_wins(spoken: str) -> None:
    provider = FakePronunciations()
    resolver = CommandResolver(load_command_packs(Path("config/commands")).specs,
                               capabilities=CapabilityReport(can_select_text_range=True,
                                                             can_move_caret_to_text=True),
                               pronunciation_service=PronunciationService(provider=provider))
    result = resolver.resolve(spoken, "utt", snapshot("write "))
    assert result.plan is not None
    target = result.matches[0].slot_values["phrase"]
    assert isinstance(target, ResolvedTextTarget)
    assert (target.text, target.match_strategy) == ("write", "phonetic")
    provider.calls.clear()
    exact = resolver.resolve(spoken, "utt", snapshot("right     write "))
    assert exact.plan is not None
    assert exact.matches[0].slot_values["phrase"].match_strategy == "exact_normalized"
    assert provider.calls == []
    assert resolver.for_listens_when({"awake"}).pronunciation_service is resolver.pronunciation_service


def test_nearest_homophone_and_forward_tie() -> None:
    target, evidence = lookup("right", snapshot("write ", " rite"))
    assert target is not None and target.text == "rite"
    assert target.direction == "forward"
    assert evidence.phonetic.shortlist[0].text == "rite"
    assert evidence.phonetic.best_score == 1


def test_proximity_band_does_not_allow_a_poor_nearer_match() -> None:
    words = {"query": tuple("abcdefghij"), "best": tuple("abcdefghij"),
             "near": tuple("abcdefghiX")}
    target, evidence = lookup("query", snapshot("best          near "),
                       PhoneticsConfig(minimum_similarity=.8, proximity_band=.05), words)
    assert target is not None and target.text == "best"
    assert next(row for row in evidence.phonetic.candidates if row.text == "near").disposition == "outside_best_score_band"
    target, evidence = lookup("query", snapshot("best          near "),
                       PhoneticsConfig(minimum_similarity=.8, proximity_band=.1), words)
    assert target is not None and target.text == "near"
    assert next(row for row in evidence.phonetic.candidates if row.text == "best").disposition == "lost_proximity_tiebreak"


@pytest.mark.parametrize("score_threshold,matched", [(.8, True), (.81, False)])
def test_threshold_boundary(score_threshold: float, matched: bool) -> None:
    target, _ = lookup("query", snapshot("word"),
                       PhoneticsConfig(minimum_similarity=score_threshold),
                       {"query": tuple("abcde"), "word": tuple("abcdX")})
    assert (target is not None) == matched


def test_word_counts_punctuation_and_dominated_enclosing_spans() -> None:
    target, _ = lookup("icecream", snapshot("(ice, cream)!"), words={
        "icecream": ("ai", "s", "k", "r", "ee", "m"),
        "ice": ("ai", "s"), "cream": ("k", "r", "ee", "m"),
    })
    assert target is not None and target.text == "ice, cream"
    # Adding a one-phone suffix still qualifies at .8, but the exact phone span wins.
    target, evidence = lookup("query", snapshot("word a "), words={
        "query": tuple("abcd"), "word": tuple("abcd"), "a": ("z",),
    })
    assert target is not None and target.text == "word"
    assert next(row for row in evidence.phonetic.candidates if row.text == "word a").disposition == "encloses_equal_or_better_match"
    assert next(row for row in evidence.phonetic.candidates if row.text == "a").disposition == "below_threshold"


@pytest.mark.parametrize("barrier", ["\n", "\r", "\ufffc", "\u2028"])
def test_no_candidate_crosses_structural_barriers(barrier: str) -> None:
    target, _ = lookup("query", snapshot(f"one{barrier}two"), words={
        "query": ("a", "b"), "one": ("a",), "two": ("b",),
    })
    assert target is None


def test_selection_gaps_and_empty_pronunciations_are_barriers() -> None:
    context = replace(snapshot("one", "two"), selection=SelectionContext(
        is_collapsed=False, text="unknown", text_truncated=True,
    ))
    words = {"query": ("a", "b"), "one": ("a",), "two": ("b",), "empty": ()}
    assert lookup("query", context, words=words)[0] is None
    assert lookup("query", snapshot("one empty two"), words=words)[0] is None


def test_truncated_outer_words_are_excluded_and_complete_words_remain() -> None:
    assert lookup("right", snapshot("write", before_truncated=True))[0] is None
    target, _ = lookup("right", snapshot("fragment write ", before_truncated=True))
    assert target is not None and target.text == "write"
    assert lookup("right", snapshot(after="write", after_truncated=True))[0] is None


def test_unicode_word_boundaries_and_apostrophes() -> None:
    text = "(Straße l’eau can't cafe\u0301)"
    assert [word.text for word in lexical_words(text)] == ["Straße", "l’eau", "can't", "cafe\u0301"]
    target, _ = lookup("query", snapshot(text), words={"query": ("x",), "strasse": ("x",)})
    assert target is not None and target.text == "Straße"
    assert text[target.start_offset:target.end_offset] == "Straße"


def test_nearby_only_and_document_mapping_through_collapsed_whitespace() -> None:
    context = replace(snapshot("left \twrite", " end"), document=DocumentContext(
        full_text="prefix left  write end suffix", full_text_available=True,
    ))
    target, _ = lookup("right", context)
    assert target is not None and target.source == "document"
    assert (target.start_offset, target.end_offset) == (13, 18)
    context = replace(snapshot("nothing "), document=DocumentContext(
        full_text="write nothing suffix", full_text_available=True,
    ))
    assert lookup("right", context)[0] is None


def test_ambiguous_document_anchor_retains_surrounding_coordinates() -> None:
    context = replace(snapshot("write "), document=DocumentContext(
        full_text="write write ", full_text_available=True,
    ))
    target, _ = lookup("right", context)
    assert target is not None and target.source == "surrounding"


def test_disabled_over_limit_and_password_observe_only() -> None:
    _, evidence = lookup("right", snapshot("write"), PhoneticsConfig(enabled=False))
    assert evidence.phonetic.status == "disabled"
    _, evidence = lookup("one two", snapshot("write"), PhoneticsConfig(max_tokens=1))
    assert evidence.phonetic.status == "over_limit"
    context = replace(snapshot("write"), focus=FocusContext(is_editable=True, is_password=True))
    target, _ = lookup("right", context)
    assert target is not None


def test_cache_deduplication_eviction_and_native_failure_latch() -> None:
    provider = FakePronunciations()
    service = PronunciationService(PhoneticsConfig(cache_size=2), provider)
    service.pronounce(("Right", "right", "write"))
    service.pronounce(("right",))
    assert provider.calls == [("right", "write")]
    service.pronounce(("rite",))
    service.pronounce(("write",))
    assert provider.calls[-1] == ("write",)

    class Broken(FakePronunciations):
        def pronounce(self, words):
            self.calls.append(tuple(words))
            raise OSError("missing native DLL")

    broken = Broken()
    service = PronunciationService(provider=broken)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="missing native DLL"):
            service.pronounce(("right",))
    assert len(broken.calls) == 1


class GatedPronunciations(FakePronunciations):
    """Blocks inside the provider call until released, optionally then failing."""

    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.gated = False
        self.fail = fail

    def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]:
        if not self.gated:
            return super().pronounce(words)
        self.calls.append(tuple(words))
        self.entered.set()
        assert self.release.wait(5.0)
        if self.fail:
            raise OSError("native call failed")
        return tuple(self.words.get(word, (f"unique:{word}",)) for word in words)


class ObservedLock:
    """A provider lock that reports every caller about to wait on it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._attempts = 0
        self._changed = threading.Condition()

    def __enter__(self) -> Self:
        with self._changed:
            self._attempts += 1
            self._changed.notify_all()
        self._lock.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self._lock.release()

    def wait_for_attempts(self, count: int) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: self._attempts >= count, 5.0)


def _in_thread(call) -> tuple[threading.Thread, list[object]]:
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(call())
        except RuntimeError as exc:  # the only error pronounce raises
            outcome.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def test_a_cached_lookup_never_waits_on_a_running_provider_call() -> None:
    provider = GatedPronunciations()
    service = PronunciationService(provider=provider)
    service.pronounce(("right",))
    provider.gated = True
    slow, slow_outcome = _in_thread(lambda: service.pronounce(("uncached",)))
    assert provider.entered.wait(5.0)

    cached, cached_outcome = _in_thread(lambda: service.pronounce(("Right",)))
    cached.join(5.0)

    # The cached lookup finished while the provider call is still blocked.
    assert not cached.is_alive() and slow.is_alive()
    assert cached_outcome == [(("r", "ai", "t"),)]
    provider.release.set()
    slow.join(5.0)
    assert slow_outcome == [(("unique:uncached",),)]


def test_a_caller_queued_behind_a_failing_call_gets_the_latch_without_a_second_call() -> None:
    provider = GatedPronunciations(fail=True)
    provider.gated = True
    service = PronunciationService(provider=provider)
    observed = ObservedLock()
    service._provider_lock = observed  # type: ignore[assignment]

    first, first_outcome = _in_thread(lambda: service.pronounce(("right",)))
    assert provider.entered.wait(5.0)
    # The second caller passed the unlocked latch check before the failure
    # and is now waiting for the provider the first caller holds.
    second, second_outcome = _in_thread(lambda: service.pronounce(("write",)))
    assert observed.wait_for_attempts(2)
    provider.release.set()
    first.join(5.0)
    second.join(5.0)

    assert not first.is_alive() and not second.is_alive()
    assert isinstance(first_outcome[0], RuntimeError)
    assert isinstance(second_outcome[0], RuntimeError)
    assert str(second_outcome[0]) == str(first_outcome[0]) == "OSError: native call failed"
    assert provider.calls == [("right",)]


def test_final_quality_payload_only_and_leading_to_exact_precedence() -> None:
    provider = FakePronunciations()
    resolver = CommandResolver(load_command_packs(Path("config/commands")).specs,
                               capabilities=CapabilityReport(can_select_text_range=True),
                               pronunciation_service=PronunciationService(provider=provider))
    context = snapshot("write ")
    candidate = RecognitionCandidate(source="general", text="select fallback",
                                     tokens=("select", "fallback"), candidate_id="c")
    arbitration = Phase3CandidateArbitrator().resolve((candidate,), resolver, "utt", context)
    assert provider.calls == []
    selected = arbitration.selected
    assert selected is not None and selected.program_resolution is not None
    rebound, _ = resolver.bind_open_tail_payload(selected.resolution, selected.program_resolution,
                                                 "right", context, payload_from_quality=True)
    assert rebound.plan is not None
    assert "fallback" not in provider.calls[0]
    assert rebound.matches[0].slot_values["phrase"].text == "write"

    provider.calls.clear()
    candidate = replace(candidate, text="select write", tokens=("select", "write"))
    arbitration = Phase3CandidateArbitrator().resolve((candidate,), resolver, "utt", context)
    selected = arbitration.selected
    assert selected is not None and selected.program_resolution is not None
    rebound, _ = resolver.bind_open_tail_payload(selected.resolution, selected.program_resolution,
                                                 "to write", context, payload_from_quality=True)
    assert rebound.plan is not None
    assert rebound.matches[0].slot_values["phrase"].match_strategy == "exact_normalized"
    assert provider.calls == []


def test_custom_resolver_is_authoritative() -> None:
    provider = FakePronunciations()

    class Custom:
        def resolve(self, tokens, context):
            return SlotResolutionFailure("text_not_found", "custom miss")

    resolver = CommandResolver(load_command_packs(Path("config/commands")).specs,
                               capabilities=CapabilityReport(can_select_text_range=True),
                               context_slot_resolver=Custom(),
                               pronunciation_service=PronunciationService(provider=provider))
    assert resolver.resolve("select right", "utt", snapshot("write")).plan is None
    assert provider.calls == []


def test_retained_exact_match_precedes_nearby_phonetic_match() -> None:
    provider = FakePronunciations()
    resolver = CommandResolver(load_command_packs(Path("config/commands")).specs,
                               capabilities=CapabilityReport(can_select_text_range=True),
                               pronunciation_service=PronunciationService(provider=provider))
    context = snapshot(" write ", before_truncated=True, before_edge="contiguous")
    candidate = RecognitionCandidate(source="general", text="select right",
                                     tokens=("select", "right"))
    selected = Phase3CandidateArbitrator().resolve((candidate,), resolver, "utt", context).selected
    assert selected is not None and selected.program_resolution is not None
    lease = DictationContinuityLease("chain", "dictated", "right write ", 1, 2, 3)
    result, _ = resolver.bind_open_tail_payload(selected.resolution, selected.program_resolution,
                                                "right", context, continuity_lease=lease)
    assert result.plan is not None
    assert result.matches[0].slot_values["phrase"].source == "dictation_continuity"
    assert result.text_target_diagnostics.search_status == "matched"
    assert provider.calls == []


def test_unavailable_fallback_preserves_exact_failure_and_recovers_exact_commands() -> None:
    class Broken(FakePronunciations):
        def pronounce(self, words):
            raise OSError("unavailable fixture")

    resolver = CommandResolver(load_command_packs(Path("config/commands")).specs,
                               capabilities=CapabilityReport(can_select_text_range=True),
                               pronunciation_service=PronunciationService(provider=Broken()))
    failed = resolver.resolve("select right", "utt", snapshot("write"))
    assert failed.rejection_reason == "text_not_found"
    assert failed.text_target_diagnostics.phonetic.status == "unavailable"
    assert "unavailable fixture" in failed.text_target_diagnostics.phonetic.error
    assert resolver.resolve("select write", "utt", snapshot("write")).plan is not None


def test_single_ipa_phone_is_not_split_into_code_points() -> None:
    # These two phones have some code points in common, but no matching phones.
    target, _ = lookup("query", snapshot("word"), PhoneticsConfig(minimum_similarity=.5),
                       {"query": ("t͡ʃ",), "word": ("t͡s",)})
    assert target is None


def test_diagnostics_expose_actual_phones_scores_and_explicit_optout() -> None:
    _, evidence = lookup("right", snapshot("write"))
    fields = text_target_diagnostic_fields(TextTargetResolutionObserved("utt", evidence))
    assert fields["match_strategy"] == "phonetic"
    assert fields["phonetic_text"] == "write"
    assert fields["phonetic_similarity"] == 1
    assert fields["phonetic_query_phones"] == "r|ai|t"
    assert evidence.without_text().phonetic.shortlist == ()


def test_config_validation_and_configuration_identity(tmp_path: Path) -> None:
    config_path = tmp_path / "test.toml"
    config_path.write_text('[phonetics]\nenabled = false\njobs = 2\n', encoding="utf-8")
    loaded = load_config(config_path)
    assert loaded.phonetics == PhoneticsConfig(enabled=False, jobs=2)
    assert loaded.configuration_generation != replace(loaded, phonetics=PhoneticsConfig()).configuration_generation
    with pytest.raises(ValueError):
        PhoneticsConfig(jobs=0)
    with pytest.raises(ValueError):
        PhoneticsConfig(minimum_similarity=float("nan"))


def test_real_staged_backend_and_homophone_lookup() -> None:
    if not (native_root() / "libespeak-ng.dll").is_file():
        pytest.skip("run prepare_phonetics to enable native integration")
    service = PronunciationService()
    phones = service.pronounce(("right", "write"))
    assert phones[0] and phones[0] == phones[1]
    resolver = TextSlotResolver()
    context = snapshot("write")
    _, evidence = resolver.resolve_with_diagnostics(("right",), context)
    target, evidence = resolver.resolve_phonetic(("right",), context, service, evidence)
    assert target is not None and target.text == "write"
    assert evidence.phonetic.status == "matched"


def test_invalid_data_override_is_reported_instead_of_using_system_data(tmp_path: Path) -> None:
    service = PronunciationService(PhoneticsConfig(data_path=str(tmp_path)))
    with pytest.raises(RuntimeError, match="pronunciation data is missing"):
        service.pronounce(("word",))


def test_native_initialization_restores_environment_on_failure(tmp_path: Path, monkeypatch) -> None:
    import phonemizer.backend

    (tmp_path / "phontab").write_bytes(b"fixture")
    (tmp_path / "fake.dll").write_bytes(b"fixture")
    previous = "user-supplied-data-path"
    monkeypatch.setenv("ESPEAK_DATA_PATH", previous)

    def fail(*args, **kwargs):
        assert os.environ["ESPEAK_DATA_PATH"] == str(tmp_path.resolve())
        raise RuntimeError("native initialization failed")

    monkeypatch.setattr(phonemizer.backend, "EspeakBackend", fail)
    service = PronunciationService(PhoneticsConfig(
        library_path=str(tmp_path / "fake.dll"), data_path=str(tmp_path),
    ))
    with pytest.raises(RuntimeError, match="native initialization failed"):
        service.pronounce(("word",))
    assert os.environ["ESPEAK_DATA_PATH"] == previous
