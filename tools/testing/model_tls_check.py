# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Frozen HTTPS check. Run with an ephemeral self-signed loopback certificate."""

import argparse
import ssl
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.error import URLError

from voice_muffin.core.model_catalog import SMALL
from voice_muffin.core.model_http import Client
from voice_muffin.core.model_integrity import check_file


def main() -> None:
    # Resolve the loopback test inputs before making the live model request.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", help="Disposable self-signed loopback certificate (PEM)")
    parser.add_argument("key", help="Matching disposable private key (PEM)")
    args = parser.parse_args()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(args.certificate, args.key)
    client = Client()
    config = next(f for f in SMALL.files if f.name == "config.json")
    with tempfile.TemporaryDirectory() as folder, client.get(config.sources[0].url) as reply:
        target = Path(folder) / config.name
        target.write_bytes(reply.read(config.size + 1))
        check_file(target, config)
        print(f"model_tls trusted={reply.status} config_sha256={config.sha256}")
    with HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as server:
        server.socket = context.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        try:
            client.get(f"https://127.0.0.1:{server.server_port}/")
        except URLError as exc:
            if not isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise
            print(f"model_tls untrusted=rejected reason={exc.reason.verify_message}")
        else:
            raise RuntimeError("accepted self-signed certificate")


if __name__ == "__main__":
    main()
