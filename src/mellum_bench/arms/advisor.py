"""The Arm A advisor: a token-frugal Opus-4.7 planner. Planning-only (ARCHITECTURE.md §3); it emits
a short numbered plan and never executes tools. Its usage is charged to Arm A."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import ModelUsageMap, Task, Usage
from .claude import ClaudeOpts, run_claude

ADVISOR_MODEL = "claude-opus-4-7"

# Terse, plan-only system prompt. "medium reasoning" is requested but the claude CLI exposes no
# per-call effort flag, so frugality is enforced here + via max_turns=1 (documented in README).
_SYSTEM = " ".join(
    [
        "You are a planning ADVISOR for cheaper worker agents.",
        "Output ONLY a numbered plan of at most 5 short imperative steps the workers will execute.",
        "Each step <= 15 words. No preamble, no explanation, no solution, no code. Plan only.",
    ]
)


@dataclass
class PlanResult:
    plan: str
    usage: Usage
    models: ModelUsageMap = field(default_factory=dict)
    latency_ms: float = 0.0
    ok: bool = True


def make_plan(task: Task, *, cwd: str, timeout_ms: float, model: str | None = None) -> PlanResult:
    prompt = "\n".join(
        [
            f"TASK: {task.prompt.strip()}",
            f"Available fixture paths: {', '.join(task.fixtures)}",
            "Write the execution plan.",
        ]
    )
    r = run_claude(
        ClaudeOpts(
            prompt=prompt,
            cwd=cwd,
            timeout_ms=timeout_ms,
            model=model or ADVISOR_MODEL,
            system_prompt=_SYSTEM,
            max_turns=1,
        )
    )
    return PlanResult(plan=r.text, usage=r.usage, models=r.models, latency_ms=r.latency_ms, ok=r.ok)
