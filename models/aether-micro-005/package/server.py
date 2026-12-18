"""Stdlib-only local browser interface for the M005 owner package.

Serves app.html and a POST /api/generate endpoint backed by aether_infer's
learned-weight greedy generation. Binds 127.0.0.1 only. All output text
comes from the trained model; the server performs no parsing, lookup, or
answer substitution.

Usage: py -3 server.py [--weights PATH] [--port N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import aether_infer as AI  # noqa: E402


class Handler(BaseHTTPRequestHandler):
    model = None
    weights_name = ""

    def log_message(self, *a):  # keep console quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html", "/app.html"):
            self._send(200, (HERE / "app.html").read_bytes(), "text/html; charset=utf-8")
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path != "/api/generate":
            self._send(404, json.dumps({"error": "not found"}))
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            mode = req.get("mode", "qa")
            prompt = str(req.get("prompt") or "")
            max_bytes = int(req.get("max_bytes") or 32)
            max_bytes = max(1, min(128, max_bytes))
            t0 = time.time()
            if mode == "qa":
                out, terminated = AI.generate_qa(self.model, prompt, max_bytes)
            else:
                out = AI.generate_continue(self.model, prompt, max_bytes)
                terminated = None
            self._send(200, json.dumps({
                "output": AI.pretty(out),
                "terminated": terminated,
                "model": self.weights_name,
                "seconds": time.time() - t0,
            }))
        except Exception as e:  # surface model/io errors, never fabricate output
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(HERE / "aether-m005.weights.pt"))
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    model, _payload = AI.load_weights(Path(args.weights))
    Handler.model = model
    Handler.weights_name = Path(args.weights).name
    srv = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"AETHER-M005 browser interface: http://127.0.0.1:{args.port}/  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
