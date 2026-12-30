"""Loopback-only (127.0.0.1) static server for the local web dashboard shell."""

from __future__ import annotations

import functools
import http.server
from pathlib import Path

HOST = "127.0.0.1"  # Strictly loopback — never bind to 0.0.0.0
PORT = 8080
FRONTEND_DIR = Path(__file__).resolve().parent


class HardenedStaticHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()


def main() -> None:
    handler = functools.partial(HardenedStaticHandler, directory=str(FRONTEND_DIR))
    with http.server.ThreadingHTTPServer((HOST, PORT), handler) as server:
        print(f"Serving local UI strictly on http://{HOST}:{PORT} (Ctrl+C to stop)")
        server.serve_forever()


if __name__ == "__main__":
    main()
