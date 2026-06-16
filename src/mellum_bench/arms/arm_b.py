"""Arm B: Claude (pinned Opus 4.7) does the whole task headlessly, spawning its own subagents (also
pinned Opus 4.7 via --agents). All tokens charged to the arm. Transcript captured via stream-json so
scoring/judging see the full work, not a terse `result`. REAL COST."""

from __future__ import annotations

import json
import time

from ..config import Regime, Task
from ..tasks import read_fixtures, render_corpus
from .claude import ClaudeOpts, run_claude
from .types import ArmContext, ArmEvent, ArmResult, ArmArtifacts

ARM_B_MODEL = "claude-opus-4-7"

# Subagents pinned to the same model so Arm B can't silently drop to a cheaper tier.
_AGENTS = json.dumps(
    {
        "worker": {
            "description": "Gathers/summarizes from the provided corpus for a delegated subtask.",
            "prompt": "You are a worker subagent. Complete the delegated subtask precisely from the provided context and report the result.",
            "model": ARM_B_MODEL,
        }
    }
)


class _ArmB:
    id = "B"

    def run(self, task: Task, _regime: Regime, ctx: ArmContext) -> ArmResult:
        started = time.monotonic()
        corpus = render_corpus(read_fixtures(task, ctx.repo_root))
        prompt = "\n".join(
            [
                task.prompt.strip(),
                "",
                'Decompose into subtasks and spawn subagents (Task tool, subagent_type "worker") to '
                "process the corpus, then synthesize the final answer in the requested "
                "<answer>...</answer> format.",
                "",
                "===== CORPUS =====",
                corpus,
            ]
        )

        if ctx.on_event:
            ctx.on_event(
                ArmEvent(
                    "arm_b_start",
                    "Claude (Opus 4.7) working — decomposing + spawning worker subagents (Task tool)",
                )
            )
        r = run_claude(
            ClaudeOpts(
                prompt=prompt,
                cwd=ctx.cwd,
                timeout_ms=ctx.timeout_ms,
                model=ARM_B_MODEL,
                allowed_tools=["Task"],
                agents=_AGENTS,
                max_turns=30,
                stream_json=True,
            )
        )
        if ctx.on_event:
            ctx.on_event(ArmEvent("arm_b_done", "Claude finished" if r.ok else "Claude errored"))

        return ArmResult(
            arm="B",
            text=r.text,
            usage=r.usage,
            models=r.models,
            latency_ms=(time.monotonic() - started) * 1000,
            ok=r.ok,
            detail=r.error,
            artifacts=ArmArtifacts(transcript=r.text),
        )


arm_b = _ArmB()
