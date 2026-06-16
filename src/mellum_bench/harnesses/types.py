"""Harness adapter contract. A harness is a Mellum2 worker; it knows its DriveMode but nothing about
arms/regimes (ARCHITECTURE.md §3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..config import DriveMode, RunResult


@dataclass
class HarnessInput:
    prompt: str  # Full instruction for the worker (may already include the advisor's plan).
    corpus: str  # Pre-read corpus content, injected in `constrained_text` mode (no tool-calling).
    drive_mode: DriveMode
    cwd: str  # Sandbox working directory the harness is confined to (dummy key only).
    model: str  # worker model id, e.g. "mellum2" (Thinking) or "mellum2-instruct"
    proxy_url: str  # OpenAI-compatible base served by the metering proxy
    dummy_key: str
    timeout_ms: float


class Harness(Protocol):
    name: str

    def run(self, input: HarnessInput) -> RunResult: ...


__all__ = ["Harness", "HarnessInput", "RunResult"]
