# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Private frozen example. Reads one local JSON selection and one raw PCM file."""

import json
import sys
import time
from pathlib import Path

from muffin_whisper.client import Peer
from muffin_whisper.engine import WHISPER_QUALITY_INITIAL_PROMPT


def main() -> None:
    exe, version, selection, recording = sys.argv[1:]
    args = json.loads(Path(selection).read_bytes())
    peer = Peer(Path(exe), version)
    try:
        hello = peer.call("hello")
        load = peer.call("load", **args, timeout=60)
        replies = [peer.call("transcribe", prompt=WHISPER_QUALITY_INITIAL_PROMPT, beam=5,
                             suppress=True, pcm=Path(recording).read_bytes(), timeout=30)
                   for _ in range(2)]
        print(json.dumps({"hello": hello, "load": load, "replies": replies}))
    finally:
        peer.stop(time.monotonic() + 5)


if __name__ == "__main__":
    main()
