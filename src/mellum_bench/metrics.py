"""Metrics & comparison; PURE aggregation over task outcomes. Computes pass-rate, cost,
success-per-dollar, the per-regime winner, and the shallow->deep crossover task.
Never hard-codes a winner (ARCHITECTURE.md §7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .config import CostTreatment, ModelUsageMap

_EPS = 1e-9

Arm = Literal["A", "B"]
Depth = Literal["shallow", "medium", "deep"]
Lens = Literal["pass", "quality"]


@dataclass
class TaskOutcome:
    task_id: str
    arm: Arm
    regime_id: str
    depth: Depth = "shallow"
    passed: bool = False
    quality: float | None = None  # 0..1 judge score (v2: present for every task)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    models: ModelUsageMap = field(default_factory=dict)


@dataclass
class ArmAggregate:
    arm: Arm
    regime_id: str
    n: int
    pass_count: int
    pass_rate: float
    total_cost_usd: float
    mean_latency_ms: float
    mean_quality: float | None
    success_per_dollar: float
    quality_per_dollar: float  # Σ judge quality ÷ $ (headline cost-efficiency in v2)


@dataclass
class WinnerVerdict:
    regime_id: str
    winner: Arm
    metric: Literal["success_per_dollar", "quality", "pass_rate"]
    values: dict[str, float]  # {"A": ..., "B": ...}


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def aggregate(outcomes: list[TaskOutcome]) -> list[ArmAggregate]:
    """Aggregate outcomes into one record per (regime, arm)."""
    groups: dict[str, list[TaskOutcome]] = {}
    for o in outcomes:
        groups.setdefault(f"{o.regime_id} {o.arm}", []).append(o)

    out: list[ArmAggregate] = []
    for key, items in groups.items():
        regime_id, arm = key.split(" ")
        pass_count = sum(1 for o in items if o.passed)
        total_cost_usd = sum(o.cost_usd for o in items)
        qualities = [o.quality for o in items if o.quality is not None]
        quality_sum = sum(qualities)
        out.append(
            ArmAggregate(
                arm=arm,  # type: ignore[arg-type]
                regime_id=regime_id,
                n=len(items),
                pass_count=pass_count,
                pass_rate=pass_count / len(items) if items else 0.0,
                total_cost_usd=total_cost_usd,
                mean_latency_ms=_mean([o.latency_ms for o in items]),
                mean_quality=_mean(qualities) if qualities else None,
                success_per_dollar=pass_count / max(total_cost_usd, _EPS),
                quality_per_dollar=quality_sum / max(total_cost_usd, _EPS),
            )
        )
    return out


def decide_winner(
    regime_id: str, aggregates: list[ArmAggregate], cost_treatment: CostTreatment
) -> WinnerVerdict:
    """Decide the winning arm for one regime according to its cost treatment."""
    a = next((x for x in aggregates if x.regime_id == regime_id and x.arm == "A"), None)
    b = next((x for x in aggregates if x.regime_id == regime_id and x.arm == "B"), None)
    if a is None or b is None:
        raise ValueError(f"decide_winner: missing arm aggregate for regime {regime_id}")

    if cost_treatment == "success_per_dollar":
        return WinnerVerdict(
            regime_id=regime_id,
            winner="A" if a.success_per_dollar >= b.success_per_dollar else "B",
            metric="success_per_dollar",
            values={"A": a.success_per_dollar, "B": b.success_per_dollar},
        )

    # quality_only: prefer judge quality, fall back to pass-rate when no judge score present.
    have_quality = a.mean_quality is not None and b.mean_quality is not None
    av = a.mean_quality if have_quality else a.pass_rate
    bv = b.mean_quality if have_quality else b.pass_rate
    return WinnerVerdict(
        regime_id=regime_id,
        winner="B" if bv > av else "A",
        metric="quality" if have_quality else "pass_rate",
        values={"A": av, "B": bv},
    )


def find_crossover(
    outcomes: list[TaskOutcome], depth_ordered_task_ids: list[str], lens: Lens = "quality"
) -> str | None:
    """Locate the crossover: walking tasks shallow->deep, the first task where Arm B overtakes Arm A.
    `pass` lens = B succeeds where A fails; `quality` lens = B's judge score exceeds A's.
    """

    def by(task_id: str, arm: Arm) -> TaskOutcome | None:
        return next((o for o in outcomes if o.task_id == task_id and o.arm == arm), None)

    for task_id in depth_ordered_task_ids:
        a = by(task_id, "A")
        b = by(task_id, "B")
        if a is None or b is None:
            continue
        if lens == "quality" and a.quality is not None and b.quality is not None:
            b_wins = b.quality > a.quality
        else:
            b_wins = b.passed and not a.passed
        if b_wins:
            return task_id
    return None
