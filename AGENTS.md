# Agent Guide

## 0. Read This First

This file has two parts.

1. **Operational instructions** for agents of any ability. Follow these when editing the repo.
2. **Proof-based validation** for high-capability models only. If you are at or below the capability
   level of Opus 4.7 or GPT-5.5, do not spend reasoning budget re-proving the formal section. Use the
   operational instructions and the machine checks instead.

If a proof and a machine check disagree, trust the machine check and inspect the code.

This is the Python / vLLM port; module paths live under `src/mellum_bench/`.

## 1. Operational Instructions for Agents

### 1.1 Safe default workflow

1. Read `ARCHITECTURE.md` before changing benchmark logic.
2. Prefer small changes. This is an illustrative benchmark, not production infrastructure.
3. After code changes, run:

   ```bash
   pytest          # offline unit tests + security/supply-chain gate
   ```

4. Do not run paid commands unless the user explicitly asks:

   ```bash
   mellum-bench            # full benchmark; paid Claude calls
   mellum-bench-rejudge    # judge persisted answers; paid Claude calls
   pytest -m e2e           # real-cost end-to-end run
   ```

5. Do not bypass the security tests unless the user explicitly asks.
6. Do not introduce real API keys into worker harnesses. Workers use dummy keys and the local proxy.
7. Do not introduce network access into task fixture loading. Tasks read local fixture files.

### 1.2 Useful commands

```bash
pytest                  # offline unit tests, security/supply-chain checks
pytest --cov=mellum_bench  # with coverage
mellum-bench-smoke      # local Mellum2 smoke test through the proxy
mellum-bench-profile    # local per-harness latency profile
mellum-bench            # full benchmark; paid Claude calls
mellum-bench-rejudge    # judge persisted answers; paid Claude calls
```

### 1.3 Where to edit

- Task definitions: `config/tasks.yaml`
- Regime and harness pipeline: `config/regimes.yaml`
- Task loading and fixture rendering: `src/mellum_bench/tasks.py`
- Benchmark runner: `src/mellum_bench/runner.py`
- Arm A orchestration: `src/mellum_bench/arms/arm_a.py`
- Arm B orchestration: `src/mellum_bench/arms/arm_b.py`
- Claude invocation: `src/mellum_bench/arms/claude.py`
- Harness registry: `src/mellum_bench/harnesses/registry.py`
- Harness implementations: `src/mellum_bench/harnesses/*.py`
- Metrics and crossover logic: `src/mellum_bench/metrics.py`

### 1.4 Common tasks

To add a task:

1. Add fixture files under the fixture corpus.
2. Add the task to `config/tasks.yaml`.
3. Choose a supported deterministic success spec.
4. Run `pytest`.

To add a harness:

1. Implement `src/mellum_bench/harnesses/<name>.py` using the `Harness` protocol.
2. Register it in `src/mellum_bench/harnesses/registry.py`.
3. Pin its version in `config/harness-manifest.toml`.
4. Update `scripts/setup.sh`.
5. Update `tests/security/test_supply_chain.py`.
6. Reference it from `config/regimes.yaml` if Arm A should use it.
7. Run `pytest`.

### 1.5 High-risk areas

- `src/mellum_bench/arms/claude.py` makes real Claude calls when used by advisor, Arm B, or judge paths.
- `mellum-bench` and `mellum-bench-rejudge` are paid.
- `src/mellum_bench/tasks.py` is part of the determinism and local-corpus contract.
- `src/mellum_bench/bin/profile.py` kills local harness processes by name; keep subprocess invocation
  shell-free (argument arrays, never a shell string).

## 2. Proof-Based Validation Gate

This section is for formal cross-checking. If you are at or below Opus 4.7 or GPT-5.5 capability, skip
the proofs and run the machine checks. Each proof has an executable check that should be preferred when
there is doubt. The full project check remains:

```bash
pytest
```

## 3. Formal Protocol and Machine Checks

### 3.1 Preliminaries

Let `T` be the ordered list of tasks returned by `load_task_list`. Each task has a depth in
`{shallow, medium, deep}`, a prompt, a fixture list, and a success specification. Let `A = {Arm A, Arm B}`
be the two arms declared in `runner.py`.

**Definition 3.1.** An outcome is a record
`(task_id, depth, arm, regime_id, passed, quality, cost_usd, latency_ms, models)`, where `passed` is the
deterministic success indicator, `quality` is the optional judge score, `cost_usd` is the arm cost,
`latency_ms` is the arm latency, and `models` records model usage. The runner produces one outcome for
each ordered pair `(task, arm)` that completes without an uncaught exception.

### 3.2 Setup Phase

**Proposition 3.2.** If execution reaches the first arm invocation, the runner has established: (1)
Mellum2 is reachable at the vLLM upstream (`http://127.0.0.1:8000` by default); (2) the results directory
has been removed and recreated; (3) the metering proxy has been started on port 8077 pointing at the
upstream.

**Proof.** `run_benchmark` first checks reachability with `is_up(UPSTREAM)`. It then runs
`shutil.rmtree(opts.results_dir, ignore_errors=True)`, recreates the directory with `os.makedirs`, and
starts the proxy with `start_meter(port=PROXY_PORT, upstream=UPSTREAM, ...)`. ∎

**Machine check.**

```bash
grep -n 'is_up(UPSTREAM)\|shutil.rmtree(opts.results_dir\|os.makedirs(opts.results_dir\|start_meter' src/mellum_bench/runner.py
```

**Remark 3.3.** Fixture validation is performed when an arm calls `read_fixtures`. Both arms read
fixtures before constructing their corpus, so malformed fixture references fail before any model call.

**Machine check.**

```bash
grep -n 'read_fixtures' src/mellum_bench/arms/arm_a.py src/mellum_bench/arms/arm_b.py
grep -n 'realpath\|Path traversal attempt' src/mellum_bench/tasks.py
```

### 3.3 Execution Phase

For each task `t` in `T`, and each arm `a` in `[arm_a, arm_b]`, `run_benchmark`: (1) creates
`results/work/<task>/<arm>`; (2) builds an `ArmContext`; (3) invokes `a.run(t, regime, context)`; (4)
scores with `score_deterministic`; (5) scores with `judge_answer`; (6) persists artifacts and scores; (7)
appends a `TaskOutcome`.

**Theorem 3.4.** If every arm invocation, deterministic scoring call, judge invocation, persistence step,
and final report write returns normally, the final report contains exactly `|T| × 2` outcomes.

**Proof.** The nested loops visit every element of `T × [arm_a, arm_b]` exactly once. Under the
hypothesis, each iteration reaches the single `outcomes.append(...)`. No statement removes an outcome. ∎

**Machine check.**

```bash
grep -n '_ARMS = \[arm_a, arm_b\]\|for task in tasks\|for arm in _ARMS\|outcomes.append' src/mellum_bench/runner.py
```

**Corollary 3.5.** If an uncaught exception is thrown by an arm, by scoring, or by persistence, the
theorem need not hold; the function exits after the `finally` block stops the meter.

### 3.4 Scoring Phase

Each completed arm result is scored by two lenses: the **deterministic lens** (`score_deterministic`;
pure, no model cost) supplies the reproducible anchor; the **judge lens** (`judge_answer`) supplies the
headline quality comparison.

**Machine check.**

```bash
grep -n 'score_deterministic\|judge_answer\|"quality": judged.quality\|"pass": det.passed' src/mellum_bench/runner.py
```

### 3.5 Reporting Phase

The report contains: (1) the raw outcomes; (2) one aggregate per `(regime, arm)` from `aggregate`; (3) a
cost-efficiency verdict from `decide_winner(..., "success_per_dollar")`; (4) a quality verdict from
`decide_winner(..., "quality_only")`; (5) crossover points from `find_crossover`, walking tasks
shallow-to-deep. `decide_winner` uses `success_per_dollar`, not `pass_rate / mean_cost`.

**Machine check.**

```bash
grep -n 'aggregate(outcomes)\|decide_winner\|find_crossover\|success_per_dollar' src/mellum_bench/runner.py src/mellum_bench/metrics.py
```

### 3.6 Arm A

Arm A asks the advisor for a plan, then executes the configured Mellum2 harness pipeline. In the
checked-in `fair` regime the pipeline is `gather -> codex`, `summarize -> opencode`, `synthesize -> pi`.

**Proposition 3.6.** Arm A executes the configured pipeline sequentially.

**Proof.** In `arm_a.py`, the loop `for stage in regime.pipeline: ... h.run(...)` runs each harness call
before advancing. `carry` is updated after each call and used to construct the next stage prompt. ∎

**Machine check.**

```bash
grep -n 'for stage in regime.pipeline\|h.run\|carry =' src/mellum_bench/arms/arm_a.py
cat config/regimes.yaml
```

### 3.7 Arm B

Arm B builds one prompt containing the task and rendered corpus, then invokes `run_claude` with
`model=claude-opus-4-7`, `allowed_tools=["Task"]`, `agents=_AGENTS`, `stream_json=True`. The custom
`worker` subagent is pinned to the same model. The transcript is persisted.

**Machine check.**

```bash
grep -n 'ARM_B_MODEL\|allowed_tools\|agents=_AGENTS\|stream_json\|transcript' src/mellum_bench/arms/arm_b.py
```

### 3.8 Error Handling and Resource Management

**Proposition 3.7.** Once the metering proxy is started, `run_benchmark` stops it whether the loop
succeeds or fails.

**Proof.** The loop is enclosed in `try ... finally`, and the `finally` block calls `meter.stop()`. ∎

**Proposition 3.8.** Errors inside the Claude subprocess boundary are converted into `ClaudeResult`
records rather than raised by `run_claude`.

**Proof.** `run_claude` wraps `subprocess.run` in `try/except`: a `TimeoutExpired` or `OSError` returns a
`ClaudeResult(ok=False, error=...)`, and an unparseable stdout also returns `ok=False`. No path
re-raises. ∎

**Machine check.**

```bash
grep -n 'except subprocess.TimeoutExpired\|except OSError\|return ClaudeResult' src/mellum_bench/arms/claude.py
grep -n 'finally\|meter.stop' src/mellum_bench/runner.py
```

### 3.9 Extension Points

**Theorem 3.10.** A registered harness satisfying the `Harness` protocol can be used by Arm A without
changing `arm_a.py`.

**Proof.** Arm A obtains harnesses only through `get_harness(stage.harness)` and calls `run` on the
result. A new registered harness with the required name and protocol is selected by configuration, not by
a change to orchestration. ∎

**Machine check.**

```bash
grep -n 'class Harness\|def run(self, input' src/mellum_bench/harnesses/types.py
grep -n 'HARNESSES\|get_harness' src/mellum_bench/harnesses/registry.py src/mellum_bench/arms/arm_a.py
```

**Remark 3.11.** Misclassifying task depth does not change the score for an individual task, but it can
change the reported crossover point.

**Machine check.**

```bash
grep -n '_DEPTH_ORDER\|by_depth\|load_task_list' src/mellum_bench/tasks.py
grep -n 'find_crossover' src/mellum_bench/runner.py src/mellum_bench/metrics.py
```

### 3.10 Cost and Latency Accounting

The metering proxy records request metadata for local worker calls. Claude invocations report their own
cost and model usage through parsed CLI JSON. The final arm cost is `cost_usd` in the arm result: for
Arm A, advisor cost plus any metered worker usage added by `add_usage` (≈ 0); for Arm B, the cost parsed
from Claude. The cost-efficiency comparison is `success_per_dollar = pass_count / max(total_cost_usd, 1e-9)`.

**Machine check.**

```bash
grep -n 'add_usage\|cost_usd\|total_cost_usd\|success_per_dollar' src/mellum_bench/arms/arm_a.py src/mellum_bench/arms/arm_b.py src/mellum_bench/arms/claude.py src/mellum_bench/metrics.py
```

## 4. Closing Convention

This document describes the current execution protocol. Where a claim is conditional, its hypothesis is
part of the claim; removing the hypothesis generally makes the assertion false.
