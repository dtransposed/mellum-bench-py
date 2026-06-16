"""vLLM (Mellum2) lifecycle. The benchmark expects the model already served on vLLM's OpenAI-compatible
endpoint; these helpers let the harness verify readiness and, optionally, spawn it. Knows nothing of
harnesses/arms (ARCHITECTURE.md §2).
"""

from __future__ import annotations

import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_URL = "http://127.0.0.1:8000"


def is_up(url: str = DEFAULT_URL, timeout_ms: float = 2000) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/v1/models", timeout=timeout_ms / 1000) as res:
            return 200 <= res.status < 300
    except (urllib.error.URLError, OSError):
        return False


def wait_until_up(url: str = DEFAULT_URL, timeout_ms: float = 60_000) -> None:
    """Wait until the server answers /v1/models, or raise after `timeout_ms`."""
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        if is_up(url, 2000):
            return
        time.sleep(1)
    raise TimeoutError(f"Mellum2 server (vLLM) not reachable at {url} within {timeout_ms}ms")


@dataclass
class ServerHandle:
    proc: subprocess.Popen

    def stop(self) -> None:
        self.proc.terminate()


def start_server(
    *, model: str, served_model_name: str, port: int = 8000, max_model_len: int = 32768
) -> ServerHandle:
    """Spawn `vllm serve` with the Mellum2 flags. Caller must `stop()` it.

    `served_model_name` is the label the harnesses request (must equal MELLUM_MODEL); vLLM advertises
    it on /v1/models and matches it against the `model` field of each request.
    """
    proc = subprocess.Popen(
        [
            "vllm", "serve", model,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--served-model-name", served_model_name,
            "--max-model-len", str(max_model_len),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return ServerHandle(proc=proc)
