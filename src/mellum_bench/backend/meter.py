"""Metering passthrough proxy. Sits between the harness workers and the vLLM server and is the single
source of truth for Arm-A worker token/latency (ARCHITECTURE.md §3). Runs in a background thread with
the runner, which calls `set_context()` before invoking each pipeline stage so every upstream request
is attributed to (task_id, stage, harness).

Stdlib only (http.server + http.client). Buffers each upstream response, forwards it to the client
with a corrected Content-Length, and tees the body to a usage parser (handles plain JSON and SSE
`data:` chunks). The harness CLIs read non-interactively, so buffering is functionally equivalent to
streaming and avoids transfer-encoding mismatches.
"""

from __future__ import annotations

import http.client
import json
import re
import threading
import time
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# Hop-by-hop headers we must not blindly forward (we re-frame the body ourselves).
_HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host", "te", "trailer", "upgrade", "proxy-authorization", "proxy-authenticate"}

_SSE_DATA = re.compile(r"^data:\s*(\{.*\})\s*$")


@dataclass
class MeterRecord:
    ts: float
    task_id: str
    stage: str
    harness: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    path: str


def _parse_usage(body: str) -> dict | None:
    """Extract the last usage object found in a (possibly SSE) response body."""
    candidates: list[str] = []
    for line in body.splitlines():
        m = _SSE_DATA.match(line.strip())
        if m:
            candidates.append(m.group(1))
    if not candidates:
        candidates.append(body)
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("usage"), dict):
            return obj["usage"]
    return None


class Meter:
    def __init__(self, port: int, upstream: str, log_path: str | None):
        self.url = f"http://127.0.0.1:{port}"
        self._upstream = urlparse(upstream)
        self._log_path = log_path
        self._records: list[MeterRecord] = []
        self._ctx = {"task_id": "?", "stage": "?", "harness": "?"}
        self._lock = threading.Lock()

        meter = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):  # silence default stderr access log
                pass

            def _proxy(self) -> None:
                length = int(self.headers.get("Content-Length", 0) or 0)
                req_body = self.rfile.read(length) if length else b""
                started = time.monotonic()
                fwd_headers = {
                    k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP
                }
                try:
                    conn = http.client.HTTPConnection(
                        meter._upstream.hostname, meter._upstream.port, timeout=600
                    )
                    conn.request(self.command, self.path, body=req_body, headers=fwd_headers)
                    up = conn.getresponse()
                    resp_body = up.read()
                    status = up.status
                    resp_headers = [
                        (k, v) for k, v in up.getheaders() if k.lower() not in _HOP_BY_HOP
                    ]
                    conn.close()
                except OSError as e:
                    self.send_response(502)
                    self.end_headers()
                    self.wfile.write(f"meter upstream error: {e}".encode())
                    return

                try:
                    self.send_response(status)
                    for k, v in resp_headers:
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(resp_body)))
                    self.end_headers()
                    self.wfile.write(resp_body)
                except (BrokenPipeError, ConnectionResetError):
                    # The worker CLI hung up before we finished relaying the response (it had read
                    # what it needed, or its stage ended). The upstream call already completed, so we
                    # still meter it below — a client disconnect is normal for a proxy, not an error.
                    self.close_connection = True

                usage = _parse_usage(resp_body.decode("utf8", errors="replace"))
                with meter._lock:
                    ctx = dict(meter._ctx)
                rec = MeterRecord(
                    ts=started * 1000,
                    task_id=ctx["task_id"],
                    stage=ctx["stage"],
                    harness=ctx["harness"],
                    prompt_tokens=(usage or {}).get("prompt_tokens") or (usage or {}).get("input_tokens") or 0,
                    completion_tokens=(usage or {}).get("completion_tokens") or (usage or {}).get("output_tokens") or 0,
                    latency_ms=(time.monotonic() - started) * 1000,
                    path=self.path,
                )
                with meter._lock:
                    meter._records.append(rec)
                if meter._log_path:
                    with open(meter._log_path, "a", encoding="utf8") as f:
                        f.write(json.dumps(asdict(rec)) + "\n")

            def finish(self):
                # When the client has already disconnected, the base handler's final wfile flush
                # raises BrokenPipeError; swallow it so the ThreadingHTTPServer doesn't print a
                # per-thread traceback for a benign disconnect.
                try:
                    super().finish()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            do_POST = _proxy
            do_GET = _proxy
            do_PUT = _proxy
            do_DELETE = _proxy

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def set_context(self, task_id: str, stage: str, harness: str) -> None:
        with self._lock:
            self._ctx = {"task_id": task_id, "stage": stage, "harness": harness}

    def records(self) -> list[MeterRecord]:
        with self._lock:
            return list(self._records)

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def start_meter(*, port: int = 8077, upstream: str = "http://127.0.0.1:8000", log_path: str | None = None) -> Meter:
    return Meter(port=port, upstream=upstream, log_path=log_path)
