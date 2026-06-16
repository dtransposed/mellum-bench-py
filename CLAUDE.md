# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A benchmark comparing two multi-agent workflows on summarisation and context-gathering tasks:

- **Arm A** — a frugal Claude Opus 4.7 *advisor* plans once, then delegates execution to local
  **Mellum2** workers driven through three third-party agent CLIs (`codex`, `opencode`, `pi`). Worker
  marginal cost ≈ $0; only the advisor is paid.
- **Arm B** — headless Claude (Opus 4.7) does the whole task, spawning its own subagents. Paid throughout.

The same five tasks (shallow→deep) are scored by two lenses: a pure deterministic substance check (the
anchor) and an Opus 4.8 judge (the headline quality metric). The object of interest is the *crossover*:
the first task depth at which Arm B overtakes Arm A on each lens.

This is a Python / vLLM port of an original TypeScript benchmark. Mellum2 is served by **vLLM ≥ 0.22.1**
(needs a CUDA GPU); the benchmark client runs anywhere and reaches the server via `MELLUM_UPSTREAM`
(default `http://127.0.0.1:8000`).

## Read before editing

`ARCHITECTURE.md` is **normative** — it is the single source of intent and uses MUST rules that gate
review. `AGENTS.md` has the operational workflow plus a formal protocol section with machine-check
`grep` commands. Read `ARCHITECTURE.md` before changing any benchmark logic.

## Commands

```bash
pip install -e ".[dev]"     # project + pytest/pip-audit
bash scripts/setup.sh       # pinned harnesses (codex/opencode/pi) + vLLM + Pi config (VLLM_SKIP=1 to skip vLLM)

pytest                      # FREE: offline unit tests + security/supply-chain gate. Default workflow after edits.
pytest --cov=mellum_bench   # with coverage
pytest tests/test_metrics.py::test_name   # a single test
mellum-bench-smoke          # FREE: one local Mellum2 call per harness through the proxy
mellum-bench-profile        # FREE: per-harness latency decomposition (model vs harness)

mellum-bench                # PAID: full benchmark (advisor + Arm B call Claude). Writes results/report.json
mellum-bench-rejudge        # PAID (cheap): re-score persisted answers with the judge only
pytest -m e2e               # PAID: real-cost end-to-end run; needs vLLM up
```

`-m 'not e2e'` is the default (`pyproject.toml`), so plain `pytest` never spends money. **Do not run the
PAID commands unless the user explicitly asks.**

## Architecture

Strict one-way layering (enforced by `tests/security/*` and ARCHITECTURE.md §2):

```
config + fixtures (data)        scoring (pure)
        │                             │
        ▼                             ▼
backend ──▶ harnesses ──▶ arms ──▶ runner ──▶ metrics
```

Key invariants when editing:

- **`scoring/deterministic.py` MUST stay pure** — no network, filesystem, or clock. It is the
  reproducible anchor and the gate. `scoring/judge.py` is the *sole* exception that may call
  `arms/claude.py` (it is the quality metric).
- **All Arm A worker traffic MUST traverse the metering proxy** (`backend/meter.py`, port 8077), never
  the vLLM port directly. The proxy is the single source of worker token/latency truth.
- **Component code MUST NOT branch on regime or task identifiers** — behaviour is passed via typed
  config. A new harness satisfying the `Harness` protocol (`harnesses/types.py`) is selected by config,
  not by editing `arm_a.py`.
- **Models are pinned**: advisor/Arm B/Arm B-subagents on `claude-opus-4-7`; judge on `claude-opus-4-8`.
  Every `claude` invocation's `modelUsage` is persisted per outcome.
- **Tasks read only from `fixtures/`** — no live network in inputs or scoring. Answers are wrapped in
  `<answer>…</answer>`; scorers strip reasoning and grade only that region.

### Flow

`runner.py:run_benchmark` checks the upstream is up, wipes/recreates `results/`, starts the meter proxy,
then loops over `tasks × [arm_a, arm_b]`. Each iteration: build `ArmContext` → `arm.run(...)` →
`score_deterministic` → `judge_answer` → persist artifacts under `results/work/<task>/<arm>/` → append a
`TaskOutcome`. A `try/finally` guarantees the proxy stops. The report adds per-`(regime, arm)`
aggregates, a cost-efficiency verdict and a quality verdict (`decide_winner`), and crossover points
(`find_crossover`, walked shallow→deep).

- **Arm A** (`arms/arm_a.py`): advisor emits a plan, then the regime pipeline runs sequentially. The
  checked-in `fair` regime is `gather→codex`, `summarize→opencode`, `synthesize→pi`; `carry` threads
  each stage's output into the next prompt.
- **Arm B** (`arms/arm_b.py`): one prompt with task + rendered corpus → `run_claude` with
  `allowed_tools=["Task"]` and a pinned `worker` subagent; transcript persisted.
- Claude is always invoked via `arms/claude.py:run_claude`, which converts subprocess
  timeout/OS/parse errors into `ClaudeResult(ok=False, ...)` rather than raising.

## Where to edit

- Tasks: `config/tasks.yaml` (+ fixtures under `fixtures/`, + a checker case in `scoring/deterministic.py`)
- Regime / harness pipeline: `config/regimes.yaml`
- Task loading + fixture rendering: `src/mellum_bench/tasks.py`
- Harness registry / adapters: `src/mellum_bench/harnesses/{registry.py,*.py}`
- Metrics + crossover: `src/mellum_bench/metrics.py`
- Provider configs the harnesses use: `config/providers/{codex.toml,pi.models.json,opencode.json}`

### Adding a harness (the only sanctioned procedure)

Implement `harnesses/<name>.py` (the `Harness` protocol, returning a normalised `RunResult`) → register
in `registry.py` → pin its version in `config/harness-manifest.toml` → add its install line to
`scripts/setup.sh` → add it to `tests/security/test_supply_chain.py` → reference from `regimes.yaml` if
Arm A should use it → `pytest`. No other module may import an adapter directly.

## Guardrails

- Do not introduce real API keys into worker harnesses — workers use `MELLUM_DUMMY_KEY` + the local
  proxy in a sandboxed working dir. The security tests enforce this; don't bypass them without being asked.
- Do not add network access to task/fixture loading. `tasks.py` is part of the determinism + local-corpus
  contract (it guards against path traversal).
- Every Python dependency is exact-pinned in `pyproject.toml` (no ranges/`latest`/floating refs);
  `pip-audit` must report clean. Installed harness versions must equal the `config/harness-manifest.toml`
  pins.
- `bin/profile.py` kills local harness processes by name — keep subprocess calls shell-free (argument
  arrays, never a shell string).
- `MELLUM_MODEL` must match the vLLM `--served-model-name`. Recognised values: `mellum2` (Thinking,
  default) and `mellum2-instruct` (Instruct).
