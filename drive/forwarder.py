#!/usr/bin/env python3
"""forwarder — serve a directory tree over HTTP, every request mapped to a file.

Every request path is mapped onto the filesystem under --root (default: the
directory this script lives in, i.e. ~/repo/njn/drive):

    http://127.0.0.1:8095/www/oliverbob/index.html
        -> ~/repo/njn/drive/www/oliverbob/index.html

Directories resolve to index.html when present, otherwise a minimal listing.
Path traversal (".." escapes, symlinks pointing out of the root) is blocked;
only GET/HEAD are answered. Stdlib only — no dependencies.

Usage:
    ./forwarder.py                          # serve this dir on 127.0.0.1:8095
    ./forwarder.py --port 9000             # different port
    ./forwarder.py --host 0.0.0.0          # reachable off-box (careful)
    ./forwarder.py --root /some/where      # serve another tree
    FORWARDER_PORT=9000 ./forwarder.py     # env overrides work too
"""

import argparse
import html
import mimetypes
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEF_PORT = 8095
DEF_HOST = "127.0.0.1"


class Handler(BaseHTTPRequestHandler):
    server_version = "forwarder/1.0"
    root = Path(".")  # set by main(); absolute, resolved

    # -- helpers ---------------------------------------------------------
    def _target(self):
        """Map the request path to a filesystem target under root, or None.

        Returns the path even when it does not exist (caller 404s), but never
        outside the root: traversal and escaping symlinks resolve to None.
        """
        path = urllib.parse.unquote(self.path.split("?", 1)[0].split("#", 1)[0])
        rel = path.lstrip("/")
        candidate = (self.root / rel) if rel else self.root
        try:
            resolved = candidate.resolve()
            resolved.relative_to(self.root)
        except (ValueError, OSError, RuntimeError):
            return None
        return resolved

    def _send(self, code, body=b"", ctype="text/html; charset=utf-8", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def _send_file(self, target):
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        size = target.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.command != "HEAD":
            with open(target, "rb") as fh:
                while chunk := fh.read(65536):
                    self.wfile.write(chunk)

    def _listing(self, target):
        rows = []
        try:
            entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError as e:
            self._send(500, f"<body>cannot list: {html.escape(str(e))}</body>".encode())
            return
        for p in entries:
            if p.name == "forwarder.log":
                continue  # never serve our own log back
            mark = "/" if p.is_dir() else ""
            href = html.escape(urllib.parse.quote(p.name)) + mark
            rows.append(f'<li><a href="{href}">{html.escape(p.name)}{mark}</a></li>')
        rel = target.relative_to(self.root)
        label = "" if str(rel) == "." else "/" + str(rel)
        body = (
            "<!doctype html><meta charset=utf8><title>index of "
            + html.escape(str(target)) + "</title>"
            "<style>body{font:14px/1.6 system-ui;background:#111;color:#ddd;margin:2em}"
            "a{color:#8bbff5}</style>"
            f"<h1>{html.escape(label)}</h1>"
            "<ul>" + "".join(rows) + "</ul>"
        ).encode()
        self._send(200, body)

    # -- verbs -----------------------------------------------------------
    def _serve(self):
        target = self._target()
        if target is None:
            self._send(404, b"<body>not found</body>")
            return
        if target.is_dir():
            index = target / "index.html"
            if index.is_file():
                self._send_file(index)
            else:
                self._listing(target)
            return
        if target.is_file():
            self._send_file(target)
            return
        self._send(404, b"<body>not found</body>")

    def do_GET(self):
        self._serve()

    def do_HEAD(self):
        self._serve()

    def _reject(self):
        self.send_response(405)
        self.send_header("Allow", "GET, HEAD")
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _reject


def main():
    ap = argparse.ArgumentParser(description="serve a directory tree over HTTP")
    here = Path(__file__).resolve().parent
    ap.add_argument("--root", default=os.environ.get("FORWARDER_ROOT", str(here)),
                    help="directory to serve (default: this script's directory)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("FORWARDER_PORT", DEF_PORT)),
                    help=f"port (default: {DEF_PORT})")
    ap.add_argument("--host", default=os.environ.get("FORWARDER_HOST", DEF_HOST),
                    help=f"bind address (default: {DEF_HOST} — loopback only)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        sys.exit(f"forwarder: --root is not a directory: {root}")
    Handler.root = root

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"forwarder: serving {root} on http://{args.host}:{args.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()