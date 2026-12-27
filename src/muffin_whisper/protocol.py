# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Bounded, synchronous, one-outstanding-request PCM protocol."""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import IO, Any

Record = dict[str, Any]
MAX_HEADER = 1024 * 1024
MAX_PCM = 32 * 1024 * 1024
PROTOCOL = 1
FORMAT = "pcm_s16le/16000/1"
CRT = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
# Pack version both sides agree on when a source checkout runs the decoder module.
SOURCE_VERSION = "source"


def hello(version: str) -> Record:
    return {"protocol": PROTOCOL, "decoder_pack_version": version, "architecture": "AMD64",
                "abi": sys.implementation.cache_tag, "formats": [FORMAT]}


def fields(data: Record, **types: type) -> None:
    # bool and int compare equal in Python but are distinct on the wire.
    if data.keys() != types.keys() or any(type(data[k]) is not t for k, t in types.items()):
        raise ValueError(f"invalid fields, expected {list(types)}")


def _unique(pairs: list[tuple[str, Any]]) -> Record:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate fields")
    return result


def exact(pipe: IO[bytes], size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = pipe.read(size - len(data))
        if not chunk:
            raise EOFError("truncated pipe")
        data.extend(chunk)
    return bytes(data)


def read(pipe: IO[bytes]) -> Record:
    size, = struct.unpack("<I", exact(pipe, 4))
    if not 0 < size <= MAX_HEADER:
        raise ValueError("invalid header size")
    data = json.loads(exact(pipe, size).decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(data, dict) or type(data.get("id")) is not int or data["id"] <= 0:
        raise ValueError("invalid message id")
    return data


def send(pipe: IO[bytes], data: Record, pcm: bytes = b"") -> None:
    header = json.dumps(data, allow_nan=False, ensure_ascii=False).encode("utf-8")
    if len(header) > MAX_HEADER or len(pcm) != data.get("pcm_bytes", 0) or len(pcm) > MAX_PCM:
        raise ValueError("invalid frame length")
    pipe.write(struct.pack("<I", len(header)) + header)
    pipe.write(pcm)
    pipe.flush()


def request(data: Record) -> None:
    if type(data.get("id")) is not int or data["id"] <= 0:
        raise ValueError("invalid request id")
    op = data.get("op")
    if op in ("hello", "close"):
        fields(data, id=int, op=str)
    elif op == "load":
        fields(data, id=int, op=str, runtime=dict, model=dict, model_id=str, index=int)
        for selection in (data["runtime"], data["model"]):
            fields(selection, path=str, generation=str, identity=str)
            if not Path(selection["path"]).is_absolute():
                raise ValueError("absolute selection required")
        if data["model_id"] not in ("base.en", "small.en") or data["index"] < 0:
            raise ValueError("invalid model or device")
    elif op == "transcribe":
        fields(data, id=int, op=str, pcm_bytes=int, prompt=str, beam=int, suppress=bool)
        length = data["pcm_bytes"]
        if length % 2 or not 0 < length <= MAX_PCM or not 0 < data["beam"] <= 128:
            raise ValueError("invalid PCM or beam")
    else:
        raise ValueError("unknown operation")


def response(data: Record, sent: Record, version: str, loaded: Record) -> Record:
    if data["id"] != sent["id"]:
        raise ValueError("unexpected response id")
    if "error" in data:
        fields(data, id=int, error=str, detail=str)
        raise RuntimeError(f"{data['error']}: {data['detail']}")
    op = sent["op"]
    if op == "hello":
        fields(data, id=int, protocol=int, decoder_pack_version=str,
               architecture=str, abi=str, formats=list)
        if data != dict(id=sent["id"], **hello(version)):
            raise ValueError("incompatible decoder")
    elif op == "close":
        fields(data, id=int, closed=bool)
        if not data["closed"]:
            raise ValueError("missing close acknowledgement")
    else:
        extra = {"runtime": dict, "model": dict} if op == "load" else {"text": str}
        fields(data, id=int, pid=int, model_id=str, index=int, device=str,
               compute_type=str, elapsed=float, origins=dict, **extra)
        if (data["device"] != "cuda" or data["compute_type"] != "float16"
                or not math.isfinite(data["elapsed"]) or data["elapsed"] < 0
                or any(data[k] != loaded[k] for k in ("model_id", "index", *(
                    ("runtime", "model") if op == "load" else ())))):
            raise ValueError("unexpected decoder backend or selection")
    return data
