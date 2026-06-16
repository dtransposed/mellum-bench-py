"""E2E comparison; REAL COST (advisor + Arm B + judge call Claude). Marked `e2e` and excluded from
the default run; invoke with `pytest -m e2e`. Requires vLLM + harnesses + claude CLI.

Asserts the runner produces a well-formed report (every arm × task cell, costs recorded, winners +
crossover computed). The directional hypothesis (Arm A favoured on success-per-dollar, Arm B on judge
quality) is model-dependent; it is surfaced in the printed table, not hard-asserted.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from mellum_bench.backend.server import is_up
from mellum_bench.runner import UPSTREAM, RunnerOptions, run_benchmark

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def report():
    if not is_up(UPSTREAM):
        pytest.skip(f"Mellum2 not up at {UPSTREAM}; start vLLM first.")
    return run_benchmark(
        RunnerOptions(
            repo_root=str(ROOT),
            tasks_path=str(ROOT / "config" / "tasks.yaml"),
            regimes_path=str(ROOT / "config" / "regimes.yaml"),
            results_dir=str(ROOT / "results"),
            dummy_key=os.environ.get("MELLUM_DUMMY_KEY", "local-dummy"),
            timeout_ms=float(os.environ.get("BENCH_TIMEOUT_MS", 300_000)),
        )
    )


def test_outcome_for_every_arm_x_task(report):
    assert len(report.outcomes) == 10


def test_records_both_verdicts_and_both_crossovers(report):
    assert report.verdict_cost.metric == "success_per_dollar"
    assert report.verdict_quality.metric == "quality"
    assert "pass" in report.crossover
    assert "quality" in report.crossover


def test_every_outcome_records_which_models_ran(report):
    for o in report.outcomes:
        assert o.models and len(o.models) > 0


def test_charges_arm_b_real_cost_and_arm_a_only_advisor(report):
    a_cost = sum(a.total_cost_usd for a in report.aggregates if a.arm == "A")
    b_cost = sum(a.total_cost_usd for a in report.aggregates if a.arm == "B")
    assert b_cost > 0
    assert a_cost < b_cost
