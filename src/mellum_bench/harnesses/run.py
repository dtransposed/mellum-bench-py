"""Shared subprocess helper for harness adapters."""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass


@dataclass
class CliResult:
    stdout: str
    stderr: str
    code: int | None
    latency_ms: float
    timed_out: bool


def run_cli(
    bin: str, args: list[str], *, cwd: str, env: dict[str, str], timeout_ms: float, input: str | None = None
) -> CliResult:
    started = time.monotonic()
    try:
        proc = subprocess.run(
            [bin, *args],
            cwd=cwd,
            env=env,
            input=input if input is not None else "",
            capture_output=True,
            text=True,
            timeout=timeout_ms / 1000,
        )
    except subprocess.TimeoutExpired as e:
        return CliResult(
            stdout=e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or ""),
            stderr=e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or ""),
            code=None,
            latency_ms=(time.monotonic() - started) * 1000,
            timed_out=True,
        )
    except OSError as e:
        return CliResult(
            stdout="",
            stderr=str(e),
            code=-1,
            latency_ms=(time.monotonic() - started) * 1000,
            timed_out=False,
        )
    return CliResult(
        stdout=proc.stdout,
        stderr=proc.stderr,
        code=proc.returncode,
        latency_ms=(time.monotonic() - started) * 1000,
        timed_out=False,
    )


def worker_env(dummy_key: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Minimal env for a sandboxed worker: PATH + HOME + the dummy key only (no real secrets)."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "MELLUM_DUMMY_KEY": dummy_key,
        "OPENAI_API_KEY": dummy_key,  # harnesses default to this var for OpenAI-compatible providers
    }
    if extra:
        env.update(extra)
    return env
