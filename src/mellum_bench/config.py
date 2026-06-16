"""Typed configuration loading + shared types. Pure parsing/validation (file reads only).

No knowledge of harnesses/arms; this is data the rest of the system consumes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Annotated, Literal, Union

import yaml
from pydantic import BaseModel, Field, TypeAdapter

# ---------- Worker model ----------
# The local Mellum2 variant the harnesses request, routed through the meter proxy to vLLM. It is a
# label only: vLLM serves whichever model the operator loaded with --served-model-name (README §3),
# so the label and the served model must agree. Two variants are wired in the provider configs:
#   - `mellum2`          -> Mellum2-12B-A2.5B-Thinking  (default; emits reasoning)
#   - `mellum2-instruct` -> Mellum2-12B-A2.5B-Instruct  (direct, low-latency answers)
# Select with the `MELLUM_MODEL` env var. Passed as typed config; no component branches on it.
WORKER_MODEL = os.environ.get("MELLUM_MODEL", "mellum2")


# ---------- Tasks ----------
class SetEquals(BaseModel):
    type: Literal["set_equals"]
    golden: list[str] = Field(min_length=1)


class SetSubset(BaseModel):
    type: Literal["set_subset"]
    golden: list[str] = Field(min_length=1)


class KeywordsAll(BaseModel):
    type: Literal["keywords_all"]
    required: list[str] = Field(min_length=1)
    max_lines: int | None = Field(default=None, gt=0)


class Pair(BaseModel):
    file: str
    symbol: str


class PairsAll(BaseModel):
    type: Literal["pairs_all"]
    required: list[Pair] = Field(min_length=1)


class ValueAndSource(BaseModel):
    type: Literal["value_and_source"]
    value: str
    source_keyword: str


SuccessSpec = Annotated[
    Union[SetEquals, SetSubset, KeywordsAll, PairsAll, ValueAndSource],
    Field(discriminator="type"),
]


class Task(BaseModel):
    id: str
    kind: Literal["context", "summarization"]
    depth: Literal["shallow", "medium", "deep"]
    prompt: str
    fixtures: list[str]
    success: SuccessSpec


class _TasksFile(BaseModel):
    tasks: list[Task] = Field(min_length=1)


# ---------- Regimes ----------
DriveMode = Literal["constrained_text", "agentic"]
ScoringMode = Literal["deterministic", "judge"]
CostTreatment = Literal["success_per_dollar", "quality_only"]


class PipelineStage(BaseModel):
    stage: str
    harness: str


class Regime(BaseModel):
    id: str
    description: str
    drive_mode: DriveMode
    # v2: a single fair run is scored by BOTH lenses (deterministic + judge); these per-regime knobs
    # are retained as optional metadata but no longer select a single winner.
    scoring: ScoringMode | None = None
    cost_treatment: CostTreatment | None = None
    pipeline: list[PipelineStage] = Field(min_length=1)


class _RegimesFile(BaseModel):
    regimes: list[Regime] = Field(min_length=1)


# ---------- Pricing ----------
class ModelPrice(BaseModel):
    input_per_mtok: float
    output_per_mtok: float
    cache_write_per_mtok: float
    cache_read_per_mtok: float


class Pricing(BaseModel):
    models: dict[str, ModelPrice]


# ---------- Loaders ----------
def _load_yaml(path: str, adapter: TypeAdapter):
    with open(path, encoding="utf8") as f:
        return adapter.validate_python(yaml.safe_load(f))


_TASKS_ADAPTER = TypeAdapter(_TasksFile)
_REGIMES_ADAPTER = TypeAdapter(_RegimesFile)
_PRICING_ADAPTER = TypeAdapter(Pricing)


def load_tasks(path: str) -> list[Task]:
    return _load_yaml(path, _TASKS_ADAPTER).tasks


def load_regimes(path: str) -> list[Regime]:
    return _load_yaml(path, _REGIMES_ADAPTER).regimes


def load_pricing(path: str) -> Pricing:
    return _load_yaml(path, _PRICING_ADAPTER)


# ---------- Shared runtime types ----------
@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cost_usd: float = 0.0


def zero_usage() -> Usage:
    return Usage()


def add_usage(a: Usage, b: Usage) -> Usage:
    return Usage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        cache_read_tokens=a.cache_read_tokens + b.cache_read_tokens,
        cache_creation_tokens=a.cache_creation_tokens + b.cache_creation_tokens,
        cost_usd=a.cost_usd + b.cost_usd,
    )


@dataclass
class RunResult:
    text: str
    usage: Usage
    latency_ms: float
    ok: bool
    error: str | None = None


@dataclass
class ModelUsage:
    """Per-model usage captured from `claude -p` (includes subagents). Keyed by model id."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


# Map of model id -> ModelUsage.
ModelUsageMap = dict[str, ModelUsage]
