# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Local model download test server, frozen separately from Voice Muffin."""

from __future__ import annotations

import argparse
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from voice_muffin.core.model_catalog import PORTS, SMALL
from voice_muffin.core.model_integrity import check_file


def _handler(assets: Path, log: Path, primary: bool, recovery: bool) -> type[BaseHTTPRequestHandler]:
    allowed = {"/" + f.name for f in SMALL.files}
    if not recovery:
        allowed.update({"/SHA256SUMS", "/LICENSE", "/NOTICE", "/PROVENANCE.json"})
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            with log.open("a", encoding="utf-8") as stream:
                print("HEAD", self.path, file=stream)
            self.send_error(405)

        def do_GET(self) -> None:
            with log.open("a", encoding="utf-8") as stream:
                print(self.path, file=stream)
            requests.append(self.path)
            config = recovery and self.path == "/config.json"
            if self.path not in allowed or (config and primary):
                self.send_error(404)
                return
            path = assets / self.path[1:]
            if not path.is_file():
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            with path.open("rb") as content:
                if config and requests.count(self.path) == 1:
                    self.wfile.write(bytes([content.read(1)[0] ^ 1]))
                shutil.copyfileobj(content, self.wfile)

    return Handler


@contextmanager
def servers(assets: Path, work: Path, *, recovery: bool = True) -> Iterator[None]:
    if recovery:
        for file in SMALL.files:
            check_file(assets / file.name, file)
    with ExitStack() as stack:
        for index, port in enumerate(PORTS):
            log = work / ("primary.log" if index == 0 else "mirror.log")
            log.touch(exist_ok=False)
            try:
                server = stack.enter_context(ThreadingHTTPServer(
                    ("127.0.0.1", port), _handler(assets, log, index == 0, recovery)))
            except OSError as exc:
                raise OSError(f"Cannot bind loopback fixture port {port}: {exc}") from exc
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            stack.callback(server.shutdown)
        yield


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True)
    print(f"Request logs in {args.work.resolve()}", flush=True)
    with servers(args.assets, args.work):
        print("fixture_ready primary=127.0.0.1:18411 mirror=127.0.0.1:18412 requests=0",
              flush=True)
        try:
            # On Windows an unbounded Event.wait can mask Ctrl+C indefinitely.
            while True:
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
