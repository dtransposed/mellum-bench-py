"""Arm A: Opus-4.7 advisor plans once, then the sequential Mellum2 harness pipeline executes.
Advisor cost is charged to the arm; worker cost is ~$0 (tokens metered via the proxy)."""

from __future__ import annotations

import time

from ..config import WORKER_MODEL, Regime, Task, add_usage
from ..harnesses.registry import get_harness
from ..harnesses.types import HarnessInput
from ..tasks import read_fixtures, render_corpus
from .advisor import make_plan
from .types import ArmContext, ArmEvent, ArmResult, ArmArtifacts, Stage


def _preview(text: str, limit: int = 280) -> str:
    """A short single-paragraph excerpt of a worker's output, for live narration only."""
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


def _stage_prompt(stage: str, plan: str, task: Task, prev: str) -> str:
    head = f"PLAN:\n{plan}\n\nTASK: {task.prompt.strip()}"
    if stage == "gather":
        return f"{head}\n\nSTEP: Gather exactly the information the task needs. Be concise."
    if stage == "summarize":
        return f"{head}\n\nSTEP: Condense the gathered notes below for the task.\n\nNOTES:\n{prev}"
    if stage == "synthesize":
        return (
            f"{head}\n\nSTEP: Produce the FINAL answer in the exact format the task requests. "
            f"Output only the answer.\n\nWORKING NOTES:\n{prev}"
        )
    return f"{head}\n\nSTEP: {stage}.\n\nCONTEXT:\n{prev}"


class _ArmA:
    id = "A"

    def run(self, task: Task, regime: Regime, ctx: ArmContext) -> ArmResult:
        started = time.monotonic()
        plan = make_plan(task, cwd=ctx.repo_root, timeout_ms=ctx.timeout_ms)
        usage = plan.usage  # only the advisor costs money; workers are local ($0)
        ok = plan.ok
        if ctx.on_event:
            ctx.on_event(ArmEvent("plan", "Advisor (Opus 4.7) plan ready", plan.plan))

        corpus = (
            render_corpus(read_fixtures(task, ctx.repo_root))
            if regime.drive_mode == "constrained_text"
            else ""
        )

        carry = ""
        stages: list[Stage] = []
        for stage in regime.pipeline:
            h = get_harness(stage.harness)
            if ctx.set_meter_context:
                ctx.set_meter_context(task.id, stage.stage, h.name)
            if ctx.on_event:
                ctx.on_event(
                    ArmEvent("stage_start", f"{stage.stage} → {h.name} (Mellum2 worker)")
                )
            res = h.run(
                HarnessInput(
                    prompt=_stage_prompt(stage.stage, plan.plan, task, carry),
                    corpus=corpus,
                    drive_mode=regime.drive_mode,
                    cwd=ctx.cwd,
                    model=WORKER_MODEL,
                    proxy_url=ctx.proxy_url,
                    dummy_key=ctx.dummy_key,
                    timeout_ms=ctx.timeout_ms,
                )
            )
            usage = add_usage(usage, res.usage)
            carry = res.text or carry
            ok = ok and res.ok
            stages.append(Stage(stage=stage.stage, harness=h.name, text=res.text))
            if ctx.on_event:
                ctx.on_event(
                    ArmEvent("stage_done", f"{stage.stage} → {h.name}", _preview(res.text))
                )

        return ArmResult(
            arm="A",
            text=carry,
            usage=usage,
            models=plan.models,  # advisor (Opus 4.7) is the only frontier model in Arm A
            latency_ms=(time.monotonic() - started) * 1000,
            ok=ok,
            detail=f"advisor+{'->'.join(s.harness for s in regime.pipeline)}",
            artifacts=ArmArtifacts(plan=plan.plan, stages=stages),
        )


arm_a = _ArmA()
