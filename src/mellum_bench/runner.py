"""Orchestrates the single fair run (1 regime × {A,B} × 5 tasks) and scores each task by BOTH lenses:
the deterministic substance anchor and the Opus-4.8 judge (headline). Persists every plan, worker
output, final answer, Arm B transcript, and model-usage map for full auditability."""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass

from .arms.arm_a import arm_a
from .arms.arm_b import arm_b
from .arms.types import ArmContext
from .backend.meter import start_meter
from .backend.server import is_up
from .config import load_regimes
from .metrics import (
    ArmAggregate,
    TaskOutcome,
    WinnerVerdict,
    aggregate,
    decide_winner,
    find_crossover,
)
from .scoring.deterministic import score_deterministic
from .scoring.judge import judge_answer
from .tasks import load_task_list

PROXY_PORT = 8077
UPSTREAM = os.environ.get("MELLUM_UPSTREAM", "http://127.0.0.1:8000")

_ARMS = [arm_a, arm_b]


@dataclass
class RunnerOptions:
    repo_root: str
    tasks_path: str
    regimes_path: str
    results_dir: str
    dummy_key: str
    timeout_ms: float


@dataclass
class BenchReport:
    outcomes: list[TaskOutcome]
    aggregates: list[ArmAggregate]
    # Two verdicts: cost-efficiency (deterministic success-per-$) and headline quality (judge).
    verdict_cost: WinnerVerdict
    verdict_quality: WinnerVerdict
    crossover: dict[str, str | None]


def run_benchmark(opts: RunnerOptions) -> BenchReport:
    tasks = load_task_list(opts.tasks_path)
    regime = load_regimes(opts.regimes_path)[0]  # v2: a single fair run

    def log(msg: str) -> None:
        # Timestamped records allow reconstruction of the execution timeline and cost accumulation
        # without waiting for the final report.
        print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}")

    if not is_up(UPSTREAM):
        raise RuntimeError(
            f"Mellum2 not reachable at {UPSTREAM}. Start vLLM first (see README §3)."
        )

    shutil.rmtree(opts.results_dir, ignore_errors=True)
    os.makedirs(opts.results_dir, exist_ok=True)
    meter = start_meter(
        port=PROXY_PORT, upstream=UPSTREAM, log_path=os.path.join(opts.results_dir, "meter.jsonl")
    )

    log(f"Benchmark started: {len(tasks)} tasks × {len(_ARMS)} arms")
    outcomes: list[TaskOutcome] = []
    try:
        for task in tasks:
            for arm in _ARMS:
                log(f"Starting {task.id} / {arm.id}")
                work = os.path.join(opts.results_dir, "work", task.id, arm.id)
                os.makedirs(work, exist_ok=True)
                ctx = ArmContext(
                    cwd=work,
                    repo_root=opts.repo_root,
                    proxy_url=meter.url,
                    dummy_key=opts.dummy_key,
                    timeout_ms=opts.timeout_ms,
                    set_meter_context=meter.set_context,
                    on_event=None,  # batch run is non-interactive; the demo runner supplies a sink.
                )

                res = arm.run(task, regime, ctx)
                det = score_deterministic(res.text, task.success)
                judged = judge_answer(task, res.text, cwd=work, timeout_ms=opts.timeout_ms)

                log(f"  Deterministic: {'PASS' if det.passed else 'FAIL'} ({det.detail})")
                log(f"  Judge: {judged.quality:.2f}")
                log(f"  Cost: ${res.usage.cost_usd:.4f}, Latency: {res.latency_ms / 1000:.1f}s")

                # Persist everything for auditability.
                _write(os.path.join(work, "answer.txt"), res.text)
                if res.artifacts and res.artifacts.plan:
                    _write(os.path.join(work, "plan.txt"), res.artifacts.plan)
                if res.artifacts and res.artifacts.transcript:
                    _write(os.path.join(work, "transcript.txt"), res.artifacts.transcript)
                for s in (res.artifacts.stages if res.artifacts else []):
                    _write(os.path.join(work, f"stage-{s.stage}-{s.harness}.txt"), s.text)
                _write(
                    os.path.join(work, "scores.json"),
                    json.dumps(
                        {
                            "pass": det.passed,
                            "detail": det.detail,
                            "quality": judged.quality,
                            "rationale": judged.rationale,
                            "judgeRaw": judged.raw,
                            "armModels": {k: asdict(v) for k, v in res.models.items()},
                            "judgeModels": {k: asdict(v) for k, v in judged.models.items()},
                            "costUsd": res.usage.cost_usd,
                        },
                        indent=2,
                    ),
                )

                outcomes.append(
                    TaskOutcome(
                        task_id=task.id,
                        depth=task.depth,
                        arm=arm.id,
                        regime_id=regime.id,
                        passed=det.passed,
                        quality=judged.quality,
                        cost_usd=res.usage.cost_usd,
                        latency_ms=res.latency_ms,
                        models=res.models,
                    )
                )
    finally:
        meter.stop()

    total_cost = sum(o.cost_usd for o in outcomes)
    log(f"Benchmark complete: {len(outcomes)} outcomes, total cost ${total_cost:.4f}")

    aggregates = aggregate(outcomes)
    depth_order = [t.id for t in tasks]
    report = BenchReport(
        outcomes=outcomes,
        aggregates=aggregates,
        verdict_cost=decide_winner(regime.id, aggregates, "success_per_dollar"),
        verdict_quality=decide_winner(regime.id, aggregates, "quality_only"),
        crossover={
            "pass": find_crossover(outcomes, depth_order, "pass"),
            "quality": find_crossover(outcomes, depth_order, "quality"),
        },
    )
    _write(os.path.join(opts.results_dir, "report.json"), json.dumps(asdict(report), indent=2))
    return report


def _write(path: str, content: str) -> None:
    with open(path, "w", encoding="utf8") as f:
        f.write(content)
