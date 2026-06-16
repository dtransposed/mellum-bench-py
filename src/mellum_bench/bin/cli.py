"""Benchmark entrypoint. REAL COST: invokes the Opus-4.7 advisor (Arm A) and Claude (Arm B)."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

from ..runner import BenchReport, RunnerOptions, run_benchmark

REPO_ROOT = Path(__file__).resolve().parents[3]


def _render_table(report: BenchReport) -> str:
    rows = []
    for a in sorted(report.aggregates, key=lambda x: x.arm):
        q = "n/a" if a.mean_quality is None else f"{a.mean_quality:.2f}"
        sd = "∞" if math.isinf(a.success_per_dollar) else f"{a.success_per_dollar:.1f}"
        qd = "∞" if math.isinf(a.quality_per_dollar) else f"{a.quality_per_dollar:.1f}"
        rows.append(
            f"| {a.arm} | {a.pass_rate * 100:.0f}% | {q} | ${a.total_cost_usd:.4f} | "
            f"{round(a.mean_latency_ms)}ms | {sd} | {qd} |"
        )
    header = (
        "| arm | pass | judge qual | cost | latency | succ/$ | qual/$ |\n"
        "|---|---|---|---|---|---|---|"
    )

    def v(w) -> str:
        return f"**Arm {w.winner}** by {w.metric} (A={w.values['A']:.2f}, B={w.values['B']:.2f})"

    verdicts = "\n".join(
        [
            f"- Cost-efficiency lens (deterministic): {v(report.verdict_cost)} · "
            f"crossover: {report.crossover['pass'] or 'none'}",
            f"- Quality lens (Opus-4.8 judge, headline): {v(report.verdict_quality)} · "
            f"crossover: {report.crossover['quality'] or 'none'}",
        ]
    )
    return f"{header}\n" + "\n".join(rows) + f"\n\n{verdicts}"


def main() -> None:
    try:
        report = run_benchmark(
            RunnerOptions(
                repo_root=str(REPO_ROOT),
                tasks_path=str(REPO_ROOT / "config" / "tasks.yaml"),
                regimes_path=str(REPO_ROOT / "config" / "regimes.yaml"),
                results_dir=str(REPO_ROOT / "results"),
                dummy_key=os.environ.get("MELLUM_DUMMY_KEY", "local-dummy"),
                timeout_ms=float(os.environ.get("BENCH_TIMEOUT_MS", 300_000)),
            )
        )
    except Exception as e:  # noqa: BLE001 — top-level entrypoint
        print(str(e), file=sys.stderr)
        sys.exit(1)
    print("\n" + _render_table(report) + "\n")
    print(f"Full results: {REPO_ROOT / 'results' / 'report.json'}")


if __name__ == "__main__":
    main()
