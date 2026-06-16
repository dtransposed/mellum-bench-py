"""Best-effort extraction of an assistant's final text from a harness's stdout (JSON or plain)."""

from __future__ import annotations

import json
from typing import Any


def extract_text(stdout: str) -> str:
    trimmed = stdout.strip()
    if not trimmed:
        return ""
    # Try whole-output JSON first.
    from_json = _try_json(trimmed)
    if from_json is not None:
        return from_json

    # JSON-lines event streams (e.g. opencode --format json): collect assistant text parts.
    lines = [line for line in trimmed.splitlines() if line.strip()]
    collected: list[str] = []
    for line in lines:
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            collected.extend(_collect_text_parts(json.loads(s)))
        except json.JSONDecodeError:
            continue  # skip non-JSON line
    if collected:
        return "".join(collected).strip()

    # Last JSON object that yields a text field.
    for line in reversed(lines):
        v = _try_json(line.strip())
        if v is not None:
            return v
    return trimmed  # plain text fallback


def _collect_text_parts(obj: Any) -> list[str]:
    """Collect assistant `text` parts from an event object (opencode emits {part:{type:"text",text}}
    and similar). Ignores reasoning/thinking fields."""
    out: list[str] = []

    def visit(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "text" and isinstance(node.get("text"), str):
            out.append(node["text"])
        for key in ("part", "message", "content", "info"):
            if node.get(key):
                visit(node[key])
        if isinstance(node.get("content"), list):
            for c in node["content"]:
                visit(c)

    visit(obj)
    return out


def _try_json(s: str) -> str | None:
    if not (s.startswith("{") or s.startswith("[")):
        return None
    try:
        return _pluck_text(json.loads(s))
    except json.JSONDecodeError:
        return None


def _pluck_text(obj: Any) -> str | None:
    """Pull assistant text from common CLI JSON shapes."""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):
        # messages array -> last assistant content
        for item in reversed(obj):
            t = _pluck_text(item)
            if t:
                return t
        return None
    if isinstance(obj, dict):
        for key in ("result", "text", "content", "message", "response", "output"):
            v = obj.get(key)
            if isinstance(v, str):
                return v
            if isinstance(v, (dict, list)):
                nested = _pluck_text(v)
                if nested:
                    return nested
        if isinstance(obj.get("messages"), list):
            return _pluck_text(obj["messages"])
    return None
