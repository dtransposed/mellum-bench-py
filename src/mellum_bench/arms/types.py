"""Arm contract. An Arm executes one task under one regime and returns a normalised result."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol

from ..config import ModelUsageMap, Regime, Task, Usage


@dataclass
class ArmEvent:
    """A milestone emitted during arm execution, for live narration (e.g. the demo runner). Pure
    presentation: arms never branch on whether anyone is listening, and the batch runner ignores them."""

    kind: str  # e.g. "plan", "stage_start", "stage_done", "arm_b_start", "arm_b_done"
    label: str  # short human-readable headline
    detail: str | None = None  # optional body (plan text, output preview, …)


@dataclass
class ArmContext:
    cwd: str  # Sandbox working dir for this task (fixtures copied in for agentic mode).
    repo_root: str
    proxy_url: str
    dummy_key: str
    timeout_ms: float
    # Called before each Arm-A worker stage so the meter attributes tokens correctly.
    set_meter_context: Callable[[str, str, str], None] | None = None
    # Optional live-progress sink. None (the default, used by the batch runner) = no narration.
    on_event: Callable[[ArmEvent], None] | None = None


@dataclass
class Stage:
    stage: str
    harness: str
    text: str


@dataclass
class ArmArtifacts:
    plan: str | None = None  # advisor plan (Arm A)
    stages: list[Stage] = field(default_factory=list)  # Arm A worker outputs
    transcript: str | None = None  # Arm B full transcript


@dataclass
class ArmResult:
    arm: Literal["A", "B"]
    text: str  # final answer to be scored
    usage: Usage  # cost charged to this arm (advisor for A; all claude calls for B)
    models: ModelUsageMap  # which models ran (advisor for A; Arm B + subagents for B)
    latency_ms: float
    ok: bool
    detail: str | None = None
    artifacts: ArmArtifacts | None = None


class Arm(Protocol):
    id: Literal["A", "B"]

    def run(self, task: Task, regime: Regime, ctx: ArmContext) -> ArmResult: ...
