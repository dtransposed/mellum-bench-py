"""Shared headless-Claude invoker (advisor, Arm B, judge). Runs the `claude` CLI in print mode and
parses authoritative `total_cost_usd`, token usage, and the per-model `modelUsage` map (so we record
which models ran, subagents included). Uses the FULL process env (real auth). REAL COST.

Launcher is configurable for wrapped/proxied auth setups:
  CLAUDE_CMD          binary to invoke (default "claude")
  CLAUDE_PREFIX_ARGS  space-separated args inserted before the print flags (default none)
e.g. a wrapper that runs claude via `<tool> run claude-code -- <flags>` sets
  CLAUDE_CMD=<tool> CLAUDE_PREFIX_ARGS="run claude-code --". Keep such values in an uncommitted .env.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any

from ..config import ModelUsage, ModelUsageMap, Usage, zero_usage

CLAUDE_CMD = os.environ.get("CLAUDE_CMD", "claude")
CLAUDE_PREFIX_ARGS = [a for a in os.environ.get("CLAUDE_PREFIX_ARGS", "").split(" ") if a]


@dataclass
class ClaudeResult:
    text: str
    usage: Usage
    models: ModelUsageMap = field(default_factory=dict)
    structured: Any = None  # result.structured_output when --json-schema is used
    latency_ms: float = 0.0
    ok: bool = True
    error: str | None = None


@dataclass
class ClaudeOpts:
    prompt: str
    cwd: str
    timeout_ms: float
    model: str | None = None
    system_prompt: str | None = None
    allowed_tools: list[str] | None = None
    max_turns: int | None = None
    agents: str | None = None  # JSON for --agents (custom subagents, incl. their pinned model)
    stream_json: bool = False  # capture the full transcript (Arm B) instead of just `result`
    json_schema: str | None = None  # force structured output (lands in result.structured_output)


def _to_model_map(mu: dict[str, dict] | None) -> ModelUsageMap:
    out: ModelUsageMap = {}
    for model_id, u in (mu or {}).items():
        out[model_id] = ModelUsage(
            input_tokens=u.get("inputTokens", 0) or 0,
            output_tokens=u.get("outputTokens", 0) or 0,
            cost_usd=u.get("costUSD", 0) or 0,
        )
    return out


def _usage_from(j: dict) -> Usage:
    u = j.get("usage") or {}
    return Usage(
        input_tokens=u.get("input_tokens", 0) or 0,
        output_tokens=u.get("output_tokens", 0) or 0,
        cache_read_tokens=u.get("cache_read_input_tokens", 0) or 0,
        cache_creation_tokens=u.get("cache_creation_input_tokens", 0) or 0,
        cost_usd=j.get("total_cost_usd", 0) or 0,
    )


def _parse_single_json(stdout: str) -> ClaudeResult | None:
    """Parse a non-streaming `--output-format json` response.

    Newer `claude` CLIs (>=2.x) emit a JSON *array* of events `[system, assistant, result]`; older
    ones emit a single result object. Handle both: skip any leading proxy/routing noise, decode the
    first JSON value (ignoring trailing noise), then take the `result`-type event from a list or the
    object itself."""
    starts = [i for i in (stdout.find("["), stdout.find("{")) if i >= 0]
    if not starts:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(stdout[min(starts) :])
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, list):
        results = [e for e in parsed if isinstance(e, dict) and e.get("type") == "result"]
        if not results:
            return None
        j = results[-1]
    elif isinstance(parsed, dict):
        j = parsed
    else:
        return None
    return ClaudeResult(
        text=j.get("result", "") or "",
        usage=_usage_from(j),
        models=_to_model_map(j.get("modelUsage")),
        structured=j.get("structured_output"),
        latency_ms=0,
        ok=j.get("is_error") is not True,
    )


def _parse_stream_json(stdout: str) -> ClaudeResult | None:
    """Parse a stream-json transcript: concatenate assistant text, take usage/cost/models from
    `result`."""
    texts: list[str] = []
    result: dict | None = None
    for line in stdout.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "assistant" and (ev.get("message") or {}).get("content"):
            for block in ev["message"]["content"]:
                if block.get("type") == "text" and block.get("text"):
                    texts.append(block["text"])
        if ev.get("type") == "result":
            result = ev
    if result is None:
        if texts:
            return ClaudeResult(text="\n".join(texts), usage=zero_usage(), models={}, ok=True)
        return None
    return ClaudeResult(
        text="\n".join(texts) or (result.get("result", "") or ""),
        usage=_usage_from(result),
        models=_to_model_map(result.get("modelUsage")),
        ok=result.get("is_error") is not True,
    )


def run_claude(opts: ClaudeOpts) -> ClaudeResult:
    fmt = (
        ["--output-format", "stream-json", "--verbose"]
        if opts.stream_json
        else ["--output-format", "json"]
    )
    passthrough = ["-p", opts.prompt, *fmt]
    if opts.json_schema:
        passthrough += ["--json-schema", opts.json_schema]
    if opts.model:
        passthrough += ["--model", opts.model]
    if opts.system_prompt:
        passthrough += ["--append-system-prompt", opts.system_prompt]
    if opts.max_turns is not None:
        passthrough += ["--max-turns", str(opts.max_turns)]
    # `is not None` (not truthiness) so an explicit [] disables all tools (--allowedTools "");
    # None leaves the CLI default. The judge passes [] so it cannot wander into tool calls.
    if opts.allowed_tools is not None:
        passthrough += ["--allowedTools", ",".join(opts.allowed_tools)]
    if opts.agents:
        passthrough += ["--agents", opts.agents]
    args = [CLAUDE_CMD, *CLAUDE_PREFIX_ARGS, *passthrough]

    started = time.monotonic()
    try:
        proc = subprocess.run(
            args,
            cwd=opts.cwd,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=opts.timeout_ms / 1000,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        latency_ms = (time.monotonic() - started) * 1000
        return ClaudeResult(text="", usage=zero_usage(), models={}, latency_ms=latency_ms, ok=False, error="timeout")
    except OSError as e:
        latency_ms = (time.monotonic() - started) * 1000
        return ClaudeResult(text="", usage=zero_usage(), models={}, latency_ms=latency_ms, ok=False, error=str(e))

    latency_ms = (time.monotonic() - started) * 1000
    parsed = _parse_stream_json(proc.stdout) if opts.stream_json else _parse_single_json(proc.stdout)
    if parsed is None:
        return ClaudeResult(
            text="",
            usage=zero_usage(),
            models={},
            latency_ms=latency_ms,
            ok=False,
            error=(proc.stderr or "no json")[:500],
        )
    parsed.latency_ms = latency_ms
    return parsed
