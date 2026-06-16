"""Harness registry. The runner discovers harnesses here; nothing else imports adapters directly
(ARCHITECTURE.md §10). Add a harness by registering it in this map."""

from __future__ import annotations

from .codex import codex
from .opencode import opencode
from .pi import pi
from .types import Harness

HARNESSES: dict[str, Harness] = {"codex": codex, "opencode": opencode, "pi": pi}


def get_harness(name: str) -> Harness:
    h = HARNESSES.get(name)
    if h is None:
        raise ValueError(f"unknown harness: {name} (have: {', '.join(HARNESSES)})")
    return h
