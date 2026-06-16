import math

import pytest
from mellum_bench.metrics import TaskOutcome, aggregate, decide_winner, find_crossover


def outcome(*, task_id, arm, regime_id, **kw) -> TaskOutcome:
    return TaskOutcome(task_id=task_id, arm=arm, regime_id=regime_id, **kw)


class TestAggregate:
    def test_groups_and_computes_pass_rate_cost_success_per_dollar(self):
        outcomes = [
            outcome(task_id="t1", arm="A", regime_id="r", passed=True, cost_usd=0),
            outcome(task_id="t2", arm="A", regime_id="r", passed=True, cost_usd=0),
            outcome(task_id="t1", arm="B", regime_id="r", passed=True, cost_usd=1),
            outcome(task_id="t2", arm="B", regime_id="r", passed=False, cost_usd=1),
        ]
        aggs = aggregate(outcomes)
        a = next(x for x in aggs if x.arm == "A")
        b = next(x for x in aggs if x.arm == "B")
        assert a.pass_rate == 1
        assert b.pass_rate == 0.5
        # A is free -> astronomically high success-per-$ vs B's 1 success / $2.
        assert a.success_per_dollar > b.success_per_dollar
        assert b.success_per_dollar == pytest.approx(1 / 2, abs=1e-5)
        assert a.mean_quality is None

    def test_computes_mean_quality_when_present(self):
        aggs = aggregate(
            [
                outcome(task_id="t1", arm="A", regime_id="r", quality=0.4),
                outcome(task_id="t2", arm="A", regime_id="r", quality=0.6),
            ]
        )
        assert aggs[0].mean_quality == pytest.approx(0.5, abs=1e-5)


class TestDecideWinner:
    def test_success_per_dollar_favors_cheap_arm_that_ties_on_passes(self):
        aggs = aggregate(
            [
                outcome(task_id="t1", arm="A", regime_id="r", passed=True, cost_usd=0),
                outcome(task_id="t1", arm="B", regime_id="r", passed=True, cost_usd=5),
            ]
        )
        assert decide_winner("r", aggs, "success_per_dollar").winner == "A"

    def test_quality_only_favors_higher_quality_arm(self):
        aggs = aggregate(
            [
                outcome(task_id="t1", arm="A", regime_id="r", quality=0.5, cost_usd=0),
                outcome(task_id="t1", arm="B", regime_id="r", quality=0.9, cost_usd=5),
            ]
        )
        v = decide_winner("r", aggs, "quality_only")
        assert v.winner == "B"
        assert v.metric == "quality"

    def test_quality_only_falls_back_to_pass_rate(self):
        aggs = aggregate(
            [
                outcome(task_id="t1", arm="A", regime_id="r", passed=False),
                outcome(task_id="t1", arm="B", regime_id="r", passed=True),
            ]
        )
        v = decide_winner("r", aggs, "quality_only")
        assert v.metric == "pass_rate"
        assert v.winner == "B"

    def test_raises_if_arm_aggregate_missing(self):
        aggs = aggregate([outcome(task_id="t1", arm="A", regime_id="r")])
        with pytest.raises(ValueError):
            decide_winner("r", aggs, "success_per_dollar")


class TestFindCrossover:
    order = ["t1", "t2", "t3"]

    def test_finds_first_deep_task_where_b_passes_and_a_fails(self):
        outcomes = [
            outcome(task_id="t1", arm="A", regime_id="r", passed=True),
            outcome(task_id="t1", arm="B", regime_id="r", passed=True),
            outcome(task_id="t2", arm="A", regime_id="r", passed=False),
            outcome(task_id="t2", arm="B", regime_id="r", passed=True),
        ]
        assert find_crossover(outcomes, self.order) == "t2"

    def test_uses_quality_when_judged(self):
        outcomes = [
            outcome(task_id="t1", arm="A", regime_id="r", quality=0.8),
            outcome(task_id="t1", arm="B", regime_id="r", quality=0.7),
            outcome(task_id="t2", arm="A", regime_id="r", quality=0.5),
            outcome(task_id="t2", arm="B", regime_id="r", quality=0.9),
        ]
        assert find_crossover(outcomes, self.order) == "t2"

    def test_pass_lens_ignores_quality_and_uses_deterministic_pass(self):
        outcomes = [
            outcome(task_id="t1", arm="A", regime_id="r", passed=True, quality=0.9),
            outcome(task_id="t1", arm="B", regime_id="r", passed=True, quality=0.1),
            outcome(task_id="t2", arm="A", regime_id="r", passed=False, quality=0.9),
            outcome(task_id="t2", arm="B", regime_id="r", passed=True, quality=0.1),
        ]
        assert find_crossover(outcomes, self.order, "pass") == "t2"
        assert find_crossover(outcomes, self.order, "quality") is None

    def test_returns_none_when_a_never_loses(self):
        outcomes = [
            outcome(task_id="t1", arm="A", regime_id="r", passed=True),
            outcome(task_id="t1", arm="B", regime_id="r", passed=False),
        ]
        assert find_crossover(outcomes, self.order) is None
