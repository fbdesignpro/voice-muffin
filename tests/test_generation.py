# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading

import pytest

from voice_muffin.context.generation import (
    AttachedInvalidationSourceView,
    EnvironmentGenerationCounter,
)
from voice_muffin.platform.dryrun import FakeInvalidationSource


def test_concurrent_local_increments_are_never_lost() -> None:
    counter = EnvironmentGenerationCounter()
    thread_count = 8
    increments_per_thread = 500
    barrier = threading.Barrier(thread_count)

    def increment_many(index: int) -> None:
        barrier.wait()
        for _ in range(increments_per_thread):
            counter.increment(f"worker-{index}")

    threads = [
        threading.Thread(target=increment_many, args=(index,)) for index in range(thread_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)

    assert all(not thread.is_alive() for thread in threads)
    assert counter.generation() == thread_count * increments_per_thread
    assert sum(counter.counts().values()) == thread_count * increments_per_thread


def test_source_attachment_preserves_continuity_and_exposes_diagnostics() -> None:
    counter = EnvironmentGenerationCounter()
    source = FakeInvalidationSource()
    counter.increment("utterance_transaction")
    source.increment("physical_keyboard")
    before_attachment = counter.generation()

    counter.attach(source)

    assert counter.generation() == before_attachment
    assert counter.is_running()
    source.increment("foreground")
    assert counter.generation() == before_attachment + 1
    assert counter.counts() == {
        "utterance_transaction": 1,
        "physical_keyboard": 1,
        "foreground": 1,
    }

    source.stop()
    assert not counter.is_running()


def test_attachment_requires_one_running_source() -> None:
    counter = EnvironmentGenerationCounter()
    stopped = FakeInvalidationSource()
    stopped.stop()

    with pytest.raises(RuntimeError, match="not running"):
        counter.attach(stopped)

    counter.attach(FakeInvalidationSource())
    with pytest.raises(RuntimeError, match="already attached"):
        counter.attach(FakeInvalidationSource())


def test_counts_returns_a_detached_mapping() -> None:
    counter = EnvironmentGenerationCounter()
    counter.increment("local")

    counts = counter.counts()
    counts["local"] = 100

    assert counter.counts() == {"local": 1}


def test_attached_source_view_excludes_local_transaction_counts() -> None:
    counter = EnvironmentGenerationCounter()
    source = FakeInvalidationSource()
    source.increment("physical_keyboard")
    counter.increment("utterance_transaction")
    counter.attach(source)
    view = AttachedInvalidationSourceView(counter)

    assert view.is_running()
    assert view.counts() == {"physical_keyboard": 1}
    assert "utterance_transaction" not in view.counts()
