# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Standalone Windows decoder. No application imports or microphone access."""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO

from muffin_whisper import engine, protocol
from muffin_whisper.protocol import Record
from muffin_whisper.windows import activate, devices, origins, retain


def backend(model: Any, model_id: str, index: int) -> Record:
    actual = model.model
    if (actual.device != "cuda" or list(actual.device_index) != [index]
            or actual.compute_type != "float16" or not actual.model_is_loaded):
        raise RuntimeError(f"incorrect backend {actual.device} {actual.device_index} "
                           f"{actual.compute_type}")
    return {"model_id": model_id, "index": index, "device": actual.device,
                "compute_type": actual.compute_type, "pid": os.getpid()}


def serve(reader: BinaryIO, writer: BinaryIO, private: Path | None, version: str) -> None:
    """Answer one parent; private is the frozen bundle folder, None in a source checkout."""
    previous = 0
    model: Any = None
    with ExitStack() as locks:
        while True:
            msg = protocol.read(reader)
            sequence = msg["id"]
            try:
                protocol.request(msg)
                op = msg["op"]
                if sequence <= previous or (op == "hello") != (previous == 0):
                    raise ValueError("invalid request sequence")
                previous = sequence
                start = time.monotonic()
                if op == "hello":
                    reply = protocol.hello(version)
                elif op == "close":
                    protocol.send(writer, {"id": sequence, "closed": True})
                    return
                else:
                    if op == "load" and model is None:
                        runtime = retain(msg["runtime"], locks, managed=True)
                        path = retain(msg["model"], locks, managed=False)
                        model_id, index = msg["model_id"], msg["index"]
                        module = activate(runtime, private)
                        model = engine.local_model(module, path, "cuda", "float16", 0, index)
                        tokens = engine.suppression(model)
                        reply = {"runtime": msg["runtime"], "model": msg["model"]}
                    elif op == "transcribe" and model is not None:
                        pcm = protocol.exact(reader, msg["pcm_bytes"])
                        options = engine.production_decode_options(
                            beam_size=msg["beam"], initial_prompt=msg["prompt"],
                            suppress_token_ids=tokens if msg["suppress"] else ())
                        reply = {"text": engine.transcribe_text(model, engine.waveform(pcm), options)}
                    else:
                        raise ValueError("load exactly one model before transcription")
                    reply.update(backend(model, model_id, index), elapsed=time.monotonic() - start,
                                 origins=origins(runtime, private))
                protocol.send(writer, dict(id=sequence, **reply))
            except Exception as exc:  # noqa: BLE001 - translate native errors at the pipe boundary.
                protocol.send(writer, {"id": sequence, "error": type(exc).__name__, "detail": str(exc)})
                return


def main() -> None:
    if sys.argv[1:] == ["--devices"]:
        print(json.dumps(devices()))
    elif sys.argv[1:] == ["--stdio"]:
        private: Path | None = None
        version = protocol.SOURCE_VERSION
        if getattr(sys, "frozen", False):
            private = Path(sys.executable).parent.resolve() / "_internal"
            version = (private / "decoder-version.txt").read_text(encoding="utf-8").strip()
        serve(sys.stdin.buffer, sys.stdout.buffer, private, version)
    else:
        raise SystemExit("expected --devices or --stdio")


if __name__ == "__main__":
    main()
