# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.applications.catalog import load_default_application_catalog
from voice_muffin.applications.store import ApplicationStore
from voice_muffin.commands.application_preferences import (
    ApplicationPreference,
    ApplicationPreferenceSnapshot,
    resolve_application,
)
from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import OpRememberApplication, ResolvedWindowTarget
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.commands.slots import SlotResolutionFailure, WindowSlotResolver
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    Rect,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import AppConfig, AudioConfig, DebugConfig, EndpointingConfig
from voice_muffin.core.events import AudioChunk, AudioFormat, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.core.json_store import StoreUnusableError
from voice_muffin.platform.application_prompt import ApplicationPrompt
from voice_muffin.platform.base import CaptureGroup, PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.show_hints import UnavailableShowHintRenderer
from voice_muffin.platform.show_targets import UnavailableShowTargetEnumerator
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    RecognitionTicket,
    RecognizerProfile,
    completed_recognition_ticket,
    failed_recognition_outcome,
    successful_recognition_outcome,
)
from voice_muffin.recognition.streaming import (
    ModeAwareStreamingRecognitionManager,
    StreamingRecognitionManager,
)
from voice_muffin.recognition.window_vocabulary import (
    WindowVocabularyInput,
    initial_prepared_bias_vocabulary,
    prepare_bias_vocabulary,
    prioritize_application_words,
)
from voice_muffin.runtime.application_controller import ApplicationController
from voice_muffin.runtime.events import ApplicationSwitchResolved
from voice_muffin.runtime.session import CommandSession
from voice_muffin.runtime.show_controller import ShowController

EXE = r"C:\Apps\Fat G\fat.exe"
BUILTIN = load_default_application_catalog()


def app_store(directory: Path) -> ApplicationStore:
    return ApplicationStore(BUILTIN, directory)


def names(store: ApplicationStore) -> ApplicationPreferenceSnapshot:
    return store.snapshot().switch_names

PREFERENCE = ApplicationPreference("fat g", EXE, "Fat G Main", "Fat G")


def window(name="main", title="Fat G Main", executable=EXE, **kwargs):
    return WindowInfo(WindowRef("test", name), title, "Fat G", app_id=executable,
                      is_visible=True, bounds=Rect(100, 100, 600, 400), **kwargs)


@pytest.mark.parametrize(("windows", "expected", "stage", "reason"), [
    ((window(title="Completely changed"), window("decoy", executable=r"C:\Other\other.exe")),
     "main", "executable", "resolved"),
    ((window(executable=EXE.upper().replace("\\", "/")),), "main", "executable", "resolved"),
    ((window(), window("other", "Fat G Other")), "main", "exact_title", "resolved"),
    ((window(title="G Fat Changed"), window("other", "Another")),
     "main", "title_keywords", "resolved"),
    ((window(executable=r"D:\Updated\fat.exe"),), "main", "exact_title", "resolved"),
    ((window(title="G Fat Changed", executable=r"D:\Updated\fat.exe"),),
     "main", "title_keywords", "resolved"),
    ((window(), window("duplicate")), None, "exact_title", "ambiguous"),
    ((window(title="Fat G One"), window("other", "Fat G Two")),
     None, "title_keywords", "ambiguous"),
    ((window(title="Other One"), window("other", "Other Two"),
      window("decoy", executable=r"C:\Other\other.exe")),
     None, "title_keywords", "not_found"),
    ((), None, "title_keywords", "not_found"),
])
def test_executable_title_and_keyword_precedence(windows, expected, stage, reason):
    result = resolve_application(PREFERENCE, windows)
    assert (None if result.window is None else result.window.ref.opaque_id) == expected
    assert (result.stage, result.reason) == (stage, reason)
    assert EXE in result.details.replace("\\\\", "\\")


def test_keyword_fallback_uses_word_prefixes_spoken_forms_and_all_words():
    preference = replace(PREFERENCE, phrase="build seven", title="obsolete")
    target = window(title="build7 report", executable=r"C:\Other\other.exe")
    assert resolve_application(preference, (target,)).window == target
    assert resolve_application(preference, (replace(target, title="seven only"),)).window is None


def test_store_survives_restart_and_preserves_unicode(tmp_path):
    store = app_store(tmp_path)
    path = store.switch_names_path
    entry = replace(PREFERENCE, title="Fat G — café 日本語")
    store.save_switch_name(entry)
    assert names(app_store(tmp_path)).entries == (entry,)
    assert not path.read_bytes().startswith(b"\xef\xbb\xbf")
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert set(raw["switch_names"][0]) == {"phrase", "executable", "title", "app_name"}
    store.save_switch_name(replace(entry, executable=r"D:\New\fat.exe"))
    assert len(names(store).entries) == 1


@pytest.mark.parametrize("contents", [
    "{bad",
    '{"schema_version": 1, "switch_names": "wrong"}',
    '{"schema_version": 1, "switch_names": [{}]}',
    '{"applications": []}',
])
def test_invalid_store_is_not_overwritten(tmp_path, contents):
    path = tmp_path / "switch-names.json"
    path.write_text(contents, encoding="utf-8")
    store = app_store(tmp_path)
    assert not names(store).available
    with pytest.raises(StoreUnusableError):
        store.save_switch_name(PREFERENCE)
    assert path.read_text(encoding="utf-8") == contents


def test_failed_replace_keeps_memory_and_disk(tmp_path, monkeypatch):
    store = app_store(tmp_path)
    store.save_switch_name(PREFERENCE)
    def fail(*args):
        raise PermissionError("locked")
    monkeypatch.setattr("voice_muffin.core.json_store.replace_file", fail)
    with pytest.raises(PermissionError):
        store.save_switch_name(replace(PREFERENCE, title="new"))
    assert names(store).entries == (PREFERENCE,)
    assert names(app_store(tmp_path)).entries == (PREFERENCE,)
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("titles", [("Fat G One", "Fat G Two"), ("Fat G Main", "Fat G Main")])
def test_ambiguous_preference_uses_ordinary_cycling(titles):
    windows = (window("first", titles[0], z_order=0), window("last", titles[1], z_order=3))
    snapshot = ContextSnapshot(windows=WindowCatalog(windows=windows),
                               capabilities=CapabilityReport(can_list_windows=True))
    ordinary = WindowSlotResolver().resolve(("fat", "g"), snapshot)
    assert isinstance(ordinary, ResolvedWindowTarget) and ordinary.ref == windows[-1].ref
    remembered = WindowSlotResolver(preferences=ApplicationPreferenceSnapshot((PREFERENCE,)))
    result = remembered.resolve(("fat", "g"), snapshot)
    assert isinstance(result, ResolvedWindowTarget)
    assert replace(result, preference_details="") == ordinary
    assert "reason=ambiguous fallback=ordinary" in result.preference_details
    reordered = replace(snapshot, windows=WindowCatalog(windows=(
        replace(windows[0], z_order=3), replace(windows[1], z_order=0),
    )))
    next_result = remembered.resolve(("fat", "g"), reordered)
    assert isinstance(next_result, ResolvedWindowTarget) and next_result.ref == windows[0].ref
    # A preference applies to the complete phrase, not every prefix of it.
    assert isinstance(remembered.resolve(("fat",), snapshot), ResolvedWindowTarget)


@pytest.mark.parametrize("executable", [EXE, r"C:\Other\other.exe"])
def test_missing_preference_uses_full_catalog_and_application_names(executable):
    windows = (replace(window("one", "Unrelated", executable), app_name="Other"),
               replace(window("two", "Unrelated", executable), app_name="Other"),
               window("ordinary", "Document", r"C:\Elsewhere\fat-g.exe"))
    snapshot = ContextSnapshot(windows=WindowCatalog(windows=windows),
                               capabilities=CapabilityReport(can_list_windows=True))
    ordinary = WindowSlotResolver().resolve(("fat", "g"), snapshot)
    resolver = WindowSlotResolver(preferences=ApplicationPreferenceSnapshot((PREFERENCE,)))
    result = resolver.resolve(("fat", "g"), snapshot)
    assert isinstance(result, ResolvedWindowTarget) and result.ref == windows[-1].ref
    assert replace(result, preference_details="") == ordinary
    assert "reason=not_found fallback=ordinary" in result.preference_details


def test_unique_preference_still_overrides_a_better_ordinary_match():
    target = replace(window(title="Renamed"), app_name="Renamed")
    decoy = window("decoy", executable=r"C:\Other\other.exe")
    snapshot = ContextSnapshot(windows=WindowCatalog(windows=(target, decoy)),
                               capabilities=CapabilityReport(can_list_windows=True))
    ordinary = WindowSlotResolver().resolve(("fat", "g"), snapshot)
    assert isinstance(ordinary, ResolvedWindowTarget) and ordinary.ref == decoy.ref
    result = WindowSlotResolver(preferences=ApplicationPreferenceSnapshot((PREFERENCE,))).resolve(
        ("fat", "g"), snapshot,
    )
    assert isinstance(result, ResolvedWindowTarget) and result.ref == target.ref
    assert "reason=resolved fallback=none" in result.preference_details


def test_shipped_command_plans_internal_action():
    specs = load_pack_file(Path("config/commands/core.windows.yaml")).specs
    result = CommandResolver(specs).resolve("remember application name", "teach", ContextSnapshot())
    assert result.plan is not None
    assert result.plan.ops == (OpRememberApplication(),)


class FakePrompt:
    def __init__(self):
        self.shown: list[ApplicationPrompt] = []
        self.hidden = 0
        self.notices = []
        self.pending = []
        self.presented = threading.Event()
        self.saved = threading.Event()

    def show(self, prompt):
        self.shown.append(prompt)
        self.presented.set()
        return True

    def hide(self):
        self.hidden += 1

    def choices(self):
        choices, self.pending = tuple(self.pending), []
        return choices

    def success(self, bounds, text):
        self.notices.append(text)
        self.saved.set()

    def stop(self, deadline):
        return True


def controller(tmp_path, *, max_words=512, can_listen=True):
    store = app_store(tmp_path)
    prompt = FakePrompt()
    events, publications = [], []
    now = [0.0]
    control = ApplicationController(
        lambda: names(store), prompt,
        load_pack_file(Path("config/commands/core.windows.yaml")).specs,
        save=store.save_switch_name, can_listen=lambda: can_listen,
        publish=lambda: publications.append(names(store)),
        emit=events.append, max_words=max_words, monotonic=lambda: now[0],
    )
    control.store = store  # type: ignore[attr-defined]
    return control, prompt, events, publications, now


def spoken_actions(prompt):
    return [(action.spoken, action.action) for action in prompt.actions]


def test_teaching_rename_replace_and_stale_confirmation(tmp_path):
    control, prompt, events, publications, _ = controller(tmp_path)
    target = window()
    assert control.begin(target) == "prompted"
    teaching = prompt.shown[-1]
    assert teaching.heading == "Name this application"
    assert (teaching.application, teaching.title, teaching.executable) == ("Fat G", "Fat G Main", EXE)
    # Saying a name is spoken-only; cancel also has a click form.
    assert spoken_actions(teaching) == [('"switch to …"', ""), ('"cancel"', "cancel")]
    teaching_generation = control.admission()
    assert control.consume("switch two fat g", teaching_generation) == "confirming"
    assert prompt.shown[-1].heading == '"switch to fat g" will now select this window'
    assert spoken_actions(prompt.shown[-1]) == [
        ('"confirm"', "confirm"), ('"switch to …"', ""), ('"cancel"', "cancel"),
    ]
    assert control.consume("confirm", teaching_generation) == "stale_input"
    assert not control.store.switch_names_path.exists()
    # Another name while confirming replaces the first; its confirm is not reused.
    renamed_from = control.admission()
    assert control.consume("switch to the big one", renamed_from) == "confirming"
    assert prompt.shown[-1].heading == '"switch to the big one" will now select this window'
    assert control.consume("confirm", renamed_from) == "stale_input"
    control.consume("switched fat g", control.admission())
    prompt.pending.append((prompt.shown[-1].epoch, "confirm"))
    control.poll()
    assert names(control.store).entries == (PREFERENCE,)
    assert len(publications) == 1 and len(prompt.notices) == 1
    assert control.admission() is None
    assert "saved" in [event.reason for event in events]
    control.begin(window(title="Fat G New"))
    control.consume("switch to fat g", control.admission())
    assert prompt.shown[-1].explanation == (
        '"switch to fat g" brings up Fat G ("Fat G Main") now.'
        " Confirming points it at this window instead."
    )
    control.consume("confirm", control.admission())
    assert names(control.store).entries[0].title == "Fat G New"


@pytest.mark.parametrize("prefix", ["switch to", "switched", "switch two"])
@pytest.mark.parametrize("replacing", [False, True])
def test_confirmation_uses_canonical_command_and_keeps_recognized_evidence(tmp_path, prefix, replacing):
    control, prompt, events, _, _ = controller(tmp_path)
    if replacing:
        control.store.save_switch_name(PREFERENCE)
    control.begin(window())
    recognized = f"{prefix} fat g"
    assert control.consume(recognized, control.admission()) == "confirming"
    assert prompt.shown[-1].heading == '"switch to fat g" will now select this window'
    explanation = prompt.shown[-1].explanation
    if replacing:
        assert explanation.startswith('"switch to fat g" already brings up this window.')
    else:
        assert explanation.startswith('Nothing is saved until you say "confirm".')
    assert events[-1].reason == "recognized"
    assert events[-1].recognized == recognized


@pytest.mark.parametrize(("said", "name"), [
    ("switch to another", "another"),
    ("Switch to My Editor!", "my editor"),
    ("switch to fat g and close", "fat g and close"),
])
def test_any_alias_after_a_switch_prefix_is_offered(tmp_path, said, name):
    control, _prompt, _, _, _ = controller(tmp_path)
    control.begin(window())
    assert control.consume(said, control.admission()) == "confirming"
    assert control.phrase == name
    control.consume("confirm", control.admission())
    assert names(control.store).find(name).executable == EXE


@pytest.mark.parametrize(("phrase", "feedback"), [
    ("switch to", 'Heard "switch to". Say "switch to" and a name, or "cancel".'),
    ("hello", 'Heard "hello". Say "switch to" and a name, or "cancel".'),
    ("confirm", 'Heard "confirm". Say "switch to" and a name, or "cancel".'),
    ("", "Didn't catch that. Say \"switch to\" and a name, or \"cancel\"."),
])
def test_invalid_teaching_stays_modal_and_says_what_it_heard(tmp_path, phrase, feedback):
    control, prompt, _, publications, _ = controller(tmp_path)
    control.begin(window())
    generation = control.admission()
    listening = prompt.shown[-1].footer
    assert control.consume(phrase, generation) == "invalid_input"
    # The repaint carries the feedback, and speech already in flight stays current.
    assert control.admission() == generation
    assert prompt.shown[-1].footer == feedback and prompt.shown[-1].feedback
    assert prompt.shown[-1].epoch > prompt.shown[-2].epoch
    assert control.consume("switch to fat g", generation) == "confirming"
    assert prompt.shown[-1].footer == listening and not prompt.shown[-1].feedback
    assert not publications and not prompt.notices and not control.store.switch_names_path.exists()


def test_a_click_on_a_repainted_prompt_is_stale(tmp_path):
    control, prompt, events, _, _ = controller(tmp_path)
    control.begin(window())
    control.consume("switch to fat g", control.admission())
    clicked = prompt.shown[-1].epoch
    control.consume("hmm", control.admission())
    prompt.pending.append((clicked, "confirm"))
    control.poll()
    assert not control.store.switch_names_path.exists()
    assert events[-1].reason == "stale_input"
    assert control.admission() is not None


def test_naming_needs_the_modal_speech_route(tmp_path):
    control, prompt, events, _, _ = controller(tmp_path, can_listen=False)
    assert control.begin(window()) == "recognition_unavailable"
    assert control.admission() is None and not prompt.shown
    assert events[-1].reason == "recognition_unavailable"


@pytest.mark.parametrize("method", ["voice", "click", "timeout", "sleep", "shutdown"])
def test_cancel_and_lifecycle_do_not_save(tmp_path, method):
    control, prompt, _, publications, now = controller(tmp_path)
    control.begin(window())
    control.consume("switch to fat g", control.admission())
    if method == "voice":
        control.consume("cancel", control.admission())
    elif method == "click":
        prompt.pending.append((prompt.shown[-1].epoch, "cancel"))
        control.poll()
    elif method == "timeout":
        now[0] = 61
        control.poll()
    elif method == "sleep":
        control.poll(asleep=True)
    else:
        control.cancel("shutdown")
    assert control.admission() is None
    assert not publications and not prompt.notices and not control.store.switch_names_path.exists()


def test_unknown_budget_and_write_failure_do_not_save(tmp_path, monkeypatch):
    control, prompt, events, publications, _ = controller(tmp_path, max_words=1)
    control.begin(window())
    assert control.consume("switch to fat g", control.admission()) == "name_too_long"
    assert prompt.shown[-1].footer.startswith('"fat g" would take "switch to" overrides past 1 different words.')
    control.max_words = 5
    assert control.consume("switch to fat g", control.admission(), unknown=True) == "invalid_input"
    assert prompt.shown[-1].footer.startswith("Didn't catch that.")
    control.consume("switch to fat g", control.admission())
    def fail(entry):
        raise PermissionError("disk locked")
    monkeypatch.setattr(control, "save", fail)
    assert control.consume("confirm", control.admission()) == "write_failed"
    assert control.admission() is None
    assert not prompt.notices and not publications
    assert "write_failed" in [event.reason for event in events]


def test_saved_words_precede_incidental_titles_under_budget():
    source = prioritize_application_words(WindowVocabularyInput(("other", "title"), 1, 0), ("fat", "g"))
    class Lexicon:
        def contains(self, word):
            return word != "unsupported"
    vocabulary = prepare_bias_vocabulary(source, initial_prepared_bias_vocabulary(("switch", "to")),
                                         ("switch", "to"), Lexicon(), mode="command_plus_context",
                                         max_dynamic_words=2)
    assert vocabulary.dynamic_words == ("fat", "g")
    empty = prioritize_application_words(WindowVocabularyInput((), 0, 0), ("fat", "g"))
    assert empty.source_candidate_words == ("fat", "g")


class Adapter:
    def __init__(self):
        self.frames = []
        self.applied = []
        self.result = AdapterFinalResult("success", text="switch to fat g")

    @property
    def model_lexicon(self):
        return self

    def contains(self, word):
        return word != "unsupported"

    def apply_bias_vocabulary(self, vocabulary):
        self.applied.append(vocabulary)

    def start_utterance(self, profile):
        pass

    def accept_audio(self, pcm):
        self.frames.append(pcm)

    def finish_utterance(self):
        return self.result

    def abort_utterance(self):
        pass

    def close(self):
        pass


def recognition_manager():
    adapters = {name: Adapter() for name in ("general", "command_bias")}
    lanes = tuple(StreamingRecognitionManager(
        adapter, RecognizerProfile(source=name),
        bias_vocabulary_mode=None if name == "general" else "command_plus_context",
        fixed_bias_words=() if name == "general" else ("switch", "to", "confirm", "cancel"),
    ) for name, adapter in adapters.items())
    manager = ModeAwareStreamingRecognitionManager(lanes)
    manager.start()
    return manager, adapters


def speech_end(identifier):
    now = time.monotonic()
    return SpeechEnd(identifier, now - .1, now, b"\0\0" * 160,
                     AudioFormat(16000, 1, 2), "end_silence")


def test_naming_speech_reaches_only_the_open_vocabulary_lane():
    manager, adapters = recognition_manager()
    try:
        start = SpeechStart("modal", time.monotonic(), 0)
        ticket = manager.begin_utterance(start, routing_mode="remember_application", routing_generation=7)
        event = speech_end("modal")
        manager.accept_frame(SpeechFrame("modal", AudioChunk(event.pcm, event.format, time.monotonic(), 0), True))
        manager.finalize_utterance(event)
        outcome = ticket.wait(1)
        # A name may be any words, so the restricted command grammar never hears it.
        assert outcome is not None and outcome.candidates[0].source == "general"
        assert ticket.routing_generation == 7 and not ticket.regular_fallback_allowed
        assert adapters["general"].frames and not adapters["command_bias"].frames
        manager.set_application_words(("fat", "g"))
        manager.offer_window_vocabulary(WindowVocabularyInput(("changed", "title"), 1, 0))
        assert manager.wait_for_window_vocabulary(("changed", "title"), time.monotonic() + 1)
        assert set(manager.prepared_bias_vocabulary.dynamic_words) == {"fat", "g", "changed", "title"}
    finally:
        assert manager.stop(time.monotonic() + 2)


def make_session(tmp_path, windows, manager=None, store=None, **session_options):
    backend = DryRunBackend(platform_context=PlatformContextSnapshot(
        windows=WindowCatalog(active_window=windows[0].ref, windows=windows),
        capabilities=CapabilityReport(can_list_windows=True, can_activate_window=True, can_send_keys=True),
        obtained_groups=frozenset(CaptureGroup), foreground_consistent=True,
    ), current_foreground_stamp=windows[0].ref)
    prompt = FakePrompt()
    store = store or app_store(tmp_path / "session")
    specs = (*load_pack_file(Path("config/commands/core.windows.yaml")).specs,
             *load_pack_file(Path("config/commands/core.meta.yaml")).specs)
    session = CommandSession(AppConfig(AudioConfig(), EndpointingConfig(), DebugConfig()), specs,
                             backend, recognition_manager=manager,
                             application_store=store, application_renderer=prompt,
                             **session_options)
    return session, backend, prompt, store


def modal_input(session, text, identifier, epoch):
    profile = RecognizerProfile(source="general")
    ticket = RecognitionTicket(identifier, (profile,), routing_mode="remember_application",
                               routing_generation=epoch, regular_fallback_allowed=False)
    ticket.complete(successful_recognition_outcome(identifier, profile, text))
    return session.process_speech_end(speech_end(identifier), ticket)


class QueuedSpeechSource:
    """Feed one utterance after each visible acknowledgement, like a live microphone."""

    def __init__(self):
        self.events = queue.Queue()

    def start(self):
        pass

    def stop(self):
        self.events.put(None)

    def __iter__(self):
        while (event := self.events.get()) is not None:
            yield event

    def speak(self, identifier):
        event = speech_end(identifier)
        self.events.put(SpeechStart(identifier, event.started_at_monotonic, 0))
        self.events.put(SpeechFrame(identifier, AudioChunk(
            event.pcm, event.format, event.started_at_monotonic, 0), True))
        self.events.put(event)


@pytest.mark.parametrize("with_show_controller", [False, True])
def test_live_speech_teaching_reaches_confirmation_and_saved_notice(tmp_path, with_show_controller):
    manager, adapters = recognition_manager()
    source = QueuedSpeechSource()
    show = (ShowController(AppConfig(AudioConfig(), EndpointingConfig(), DebugConfig()).show,
                           UnavailableShowTargetEnumerator(), UnavailableShowHintRenderer())
            if with_show_controller else None)
    session, backend, prompt, store = make_session(
        tmp_path, (window(title="fat-g"),), manager, audio_source=source, show_controller=show,
    )
    try:
        for adapter in adapters.values():
            adapter.result = AdapterFinalResult("success", text="remember application name")
        session.start()
        source.speak("begin")
        assert prompt.presented.wait(3), session.worker_errors
        assert not store.switch_names_path.exists() and not prompt.notices
        command_frames = len(adapters["command_bias"].frames)
        general_frames = len(adapters["general"].frames)

        prompt.presented.clear()
        adapters["general"].result = AdapterFinalResult("success", text="Switch to my fat editor.")
        source.speak("teach")
        assert prompt.presented.wait(3), session.worker_errors
        assert [action.action for action in prompt.shown[-1].actions] == ["confirm", "", "cancel"]
        assert prompt.shown[-1].heading == '"switch to my fat editor" will now select this window'
        assert not store.switch_names_path.exists() and not prompt.notices

        adapters["general"].result = AdapterFinalResult("success", text="Confirm.")
        source.speak("confirm")
        assert prompt.saved.wait(3), session.worker_errors
        assert names(app_store(store.data_dir)).find("my fat editor").title == "fat-g"
        assert prompt.notices == ["Remembered: switch to my fat editor"]
        assert len(adapters["command_bias"].frames) == command_frames
        assert len(adapters["general"].frames) == general_frames + 2
        assert session.recognition_routing_mode == "normal"
        assert not session.worker_errors and not backend.ops
    finally:
        session.stop()


def test_session_teaches_frozen_target_then_switches_after_restart(tmp_path):
    manager, _ = recognition_manager()
    session, backend, prompt, store = make_session(tmp_path, (window(),), manager)
    try:
        session.process_speech_end(speech_end("begin"), completed_recognition_ticket("begin", "remember application name"))
        assert prompt.shown
        assert not backend.ops and not backend.plans
        epoch = session._application_controller.admission()
        # Moving focus during the interaction must not re-anchor the preference.
        other = window("other", "Other", r"C:\Other\other.exe")
        backend.platform_context = replace(backend.platform_context,
                                           windows=WindowCatalog(other.ref, (other,)))
        backend.current_foreground_stamp = other.ref
        modal_input(session, "switch to fat g", "name", epoch)
        confirm_epoch = session._application_controller.admission()
        assert confirm_epoch != epoch
        modal_input(session, "confirm", "stale", epoch)
        assert not store.switch_names_path.exists()
        modal_input(session, "confirm", "save", confirm_epoch)
        assert names(store).entries == (PREFERENCE,)
        assert not backend.ops and not backend.plans
        assert session._application_controller.admission() is None
        changed = window("reboot-new-handle", "Renamed without original words", process_id=987)
        restored, switched_backend, _, _ = make_session(
            tmp_path, (changed, other), store=app_store(store.data_dir),
        )
        try:
            outcome = restored.process_speech_end(speech_end("switch"), completed_recognition_ticket("switch", "switch to fat g"))
            assert outcome.status == "success"
            assert switched_backend.ops[0].target.ref == changed.ref
        finally:
            restored.stop()
    finally:
        session.stop()
        manager.stop(time.monotonic() + 2)


def test_session_ambiguous_preference_switches_normally_without_a_prompt(tmp_path):
    session, backend, prompt, store = make_session(tmp_path, (
        window(title="Fat G One", z_order=0), window("two", "Fat G Two", z_order=3),
    ))
    store.save_switch_name(PREFERENCE)
    session._publish_application_preferences()
    try:
        outcome = session.process_speech_end(speech_end("ambiguous"),
                                            completed_recognition_ticket("ambiguous", "switch to fat g"))
        assert outcome.status == "success"
        assert len(backend.ops) == 1 and backend.ops[0].target.ref == window("two").ref
        assert not prompt.shown and not prompt.notices
        events = list(session.events.queue)
        resolution = next(event for event in events if isinstance(event, ApplicationSwitchResolved))
        assert resolution.reason == "ambiguous" and resolution.ordinary_fallback
        assert names(store).entries == (PREFERENCE,)
    finally:
        session.stop()


def test_session_unmatched_preference_and_ordinary_lookup_stay_silent(tmp_path):
    other = replace(window("other", "Other", r"C:\Other\other.exe"), app_name="Other")
    session, backend, prompt, store = make_session(tmp_path, (other,))
    store.save_switch_name(PREFERENCE)
    session._publish_application_preferences()
    try:
        outcome = session.process_speech_end(speech_end("missing"),
                                            completed_recognition_ticket("missing", "switch to fat g"))
        assert outcome.status != "success"
        assert not backend.ops and not backend.plans
        assert not prompt.shown and not prompt.notices
        assert backend.current_foreground_stamp == other.ref
        resolution = next(event for event in session.events.queue if isinstance(event, ApplicationSwitchResolved))
        assert resolution.reason == "not_found" and resolution.ordinary_fallback
    finally:
        session.stop()


def test_saved_phrase_remains_actionable_from_restricted_lane_after_title_changes(tmp_path):
    manager, _ = recognition_manager()
    store = app_store(tmp_path)
    store.save_switch_name(PREFERENCE)
    session, backend, _, _ = make_session(tmp_path, (window(title="Completely Renamed"),), manager, store)
    try:
        session.process_speech_end(speech_end("seed"), completed_recognition_ticket("seed", "switch to fat g"))
        # Seed and await the same endpoint vocabulary a subsequent utterance will use.
        source = manager._last_window_vocabulary
        assert manager.wait_for_window_vocabulary(source.source_candidate_words, time.monotonic() + 1)
        vocabulary = manager.prepared_bias_vocabulary
        assert vocabulary is not None and {"fat", "g"} <= set(vocabulary.dynamic_words)
        profile = RecognizerProfile(source="command_bias")
        ticket = RecognitionTicket("restricted", (profile,), bias_vocabulary=vocabulary)
        ticket.complete(successful_recognition_outcome(
            "restricted", profile, "switch to fat g", bias_vocabulary_mode="command_plus_context",
            bias_vocabulary_version=vocabulary.version,
        ))
        backend.clear()
        outcome = session.process_speech_end(speech_end("restricted"), ticket)
        assert outcome.status == "success"
        assert backend.ops[0].target.ref == window().ref
    finally:
        session.stop()
        manager.stop(time.monotonic() + 2)


def test_renderer_failure_retires_modal_route_without_a_notice(tmp_path, monkeypatch):
    control, prompt, events, _, _ = controller(tmp_path)
    def fail(prompt):
        raise RuntimeError("native renderer failed")
    monkeypatch.setattr(prompt, "show", fail)
    assert control.begin(window()) == "renderer_unavailable"
    assert control.admission() is None
    assert not prompt.notices and not control.store.switch_names_path.exists()
    assert any(event.reason == "renderer_failed" for event in events)


def test_missing_catalog_still_diagnoses_a_remembered_target():
    observed = []
    resolver = WindowSlotResolver(preferences=ApplicationPreferenceSnapshot((PREFERENCE,)),
                                  observer=lambda result, snapshot: observed.append(result))
    result = resolver.resolve(("fat", "g"), ContextSnapshot(
        capabilities=CapabilityReport(can_list_windows=True),
    ))
    assert isinstance(result, SlotResolutionFailure)
    assert observed[0].reason == "not_found" and observed[0].count == 0


def test_spoken_microphone_control_cancels_teaching_without_saving(tmp_path):
    manager, _ = recognition_manager()
    session, backend, prompt, store = make_session(tmp_path, (window(),), manager)
    try:
        session.process_speech_end(speech_end("begin-sleep"),
                                  completed_recognition_ticket("begin-sleep", "remember application name"))
        epoch = session._application_controller.admission()
        assert epoch is not None
        modal_input(session, "go to sleep", "sleep", epoch)
        assert session.mic_state == "asleep"
        assert session._application_controller.admission() is None
        assert not store.switch_names_path.exists() and not prompt.notices
        assert not backend.ops
    finally:
        session.stop()
        manager.stop(time.monotonic() + 2)


def test_noise_without_text_leaves_the_naming_prompt_as_it_is(tmp_path):
    manager, _ = recognition_manager()
    session, _backend, prompt, store = make_session(tmp_path, (window(),), manager)
    try:
        session.process_speech_end(speech_end("begin-noise"),
                                  completed_recognition_ticket("begin-noise", "remember application name"))
        generation = session._application_controller.admission()
        shown = len(prompt.shown)
        profile = RecognizerProfile(source="general")
        ticket = RecognitionTicket("noise", (profile,), routing_mode="remember_application",
                                   routing_generation=generation, regular_fallback_allowed=False)
        ticket.complete(failed_recognition_outcome("noise", (profile,), "no_text"))
        outcome = session.process_speech_end(speech_end("noise"), ticket)
        assert outcome.details == "application_no_speech"
        assert len(prompt.shown) == shown
        assert session._application_controller.admission() == generation
        modal_input(session, "hello", "heard", generation)
        assert prompt.shown[-1].footer.startswith('Heard "hello".')
        assert not store.switch_names_path.exists()
    finally:
        session.stop()
        manager.stop(time.monotonic() + 2)


def test_an_edit_made_elsewhere_reaches_the_session_through_its_worker(tmp_path):
    session, _backend, _prompt, store = make_session(tmp_path, (window(),))
    try:
        # As the Applications window would, from another thread.
        store.save_switch_name(PREFERENCE)
        assert session._application_publish_pending.is_set()
        # What the worker loop runs next, on the session's own thread.
        session._publish_application_preferences()
        assert not session._application_publish_pending.is_set()
        outcome = session.process_speech_end(
            speech_end("switch"), completed_recognition_ticket("switch", "switch to fat g")
        )
        assert outcome.status == "success"
        resolution = next(
            event for event in session.events.queue if isinstance(event, ApplicationSwitchResolved)
        )
        assert (resolution.phrase, resolution.reason) == ("fat g", "resolved")
    finally:
        session.stop()
    # A stopped session no longer claims the store's notices.
    store.delete_switch_name("fat g")
    assert not session._application_publish_pending.is_set()
