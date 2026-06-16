"""Re-score PERSISTED answers with the fixed judge; no arm re-run (cheap). Reads each
results/work/<task>/<arm>/answer.txt, re-judges, rewrites scores.json, and recomputes report.json
(quality, aggregates, verdicts, crossover). Deterministic pass + cost are taken from the prior run."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

from ..config import ModelUsage
from ..metrics import TaskOutcome, aggregate, decide_winner, find_crossover
from ..scoring.judge import judge_answer
from ..tasks import load_task_list

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"


def _outcome_from(d: dict) -> TaskOutcome:
    return TaskOutcome(
        task_id=d["task_id"],
        arm=d["arm"],
        regime_id=d["regime_id"],
        depth=d.get("depth", "shallow"),
        passed=d.get("passed", False),
        quality=d.get("quality"),
        cost_usd=d.get("cost_usd", 0.0),
        latency_ms=d.get("latency_ms", 0.0),
        models={k: ModelUsage(**v) for k, v in (d.get("models") or {}).items()},
    )


def main() -> None:
    timeout_ms = float(os.environ.get("BENCH_TIMEOUT_MS", 240_000))
    with open(RESULTS / "report.json", encoding="utf8") as f:
        report = json.load(f)
    tasks = load_task_list(str(ROOT / "config" / "tasks.yaml"))
    by_id = {t.id: t for t in tasks}

    outcomes = [_outcome_from(o) for o in report["outcomes"]]

    for o in outcomes:
        work = RESULTS / "work" / o.task_id / o.arm
        answer_path = work / "answer.txt"
        if not answer_path.exists():
            print(f"skip {o.task_id}/{o.arm}: no persisted answer")
            continue
        task = by_id[o.task_id]
        answer = answer_path.read_text(encoding="utf8")
        j = judge_answer(task, answer, cwd=str(work), timeout_ms=timeout_ms)
        o.quality = j.quality

        scores_path = work / "scores.json"
        prev = json.loads(scores_path.read_text(encoding="utf8")) if scores_path.exists() else {}
        prev.update(
            {
                "quality": j.quality,
                "rationale": j.rationale,
                "judgeRaw": j.raw,
                "judgeModels": {k: asdict(v) for k, v in j.models.items()},
            }
        )
        scores_path.write_text(json.dumps(prev, indent=2), encoding="utf8")
        print(f"{o.task_id}/{o.arm}: quality={j.quality:.2f}  «{j.rationale[:70]}»")

    aggregates = aggregate(outcomes)
    regime_id = outcomes[0].regime_id
    depth_order = [t.id for t in tasks]
    report["outcomes"] = [asdict(o) for o in outcomes]
    report["aggregates"] = [asdict(a) for a in aggregates]
    report["verdict_cost"] = asdict(decide_winner(regime_id, aggregates, "success_per_dollar"))
    report["verdict_quality"] = asdict(decide_winner(regime_id, aggregates, "quality_only"))
    report["crossover"] = {
        "pass": find_crossover(outcomes, depth_order, "pass"),
        "quality": find_crossover(outcomes, depth_order, "quality"),
    }
    (RESULTS / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(
        "\nupdated verdicts:",
        json.dumps(
            {
                "cost": report["verdict_cost"],
                "quality": report["verdict_quality"],
                "crossover": report["crossover"],
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
