# mellum-bench (Python / vLLM)

A benchmark of two multi-agent workflows for summarisation and context-gathering: **Arm A**, a frontier
*advisor* (Claude Opus 4.7) that plans once and delegates execution to local JetBrains
[Mellum2](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Thinking) workers behind three open
harnesses (`codex`, `opencode`, `pi`); and **Arm B**, Claude (Opus 4.7) performing the whole task with
its own subagents. The same five tasks are scored by two lenses: a deterministic substance check and an
Opus 4.8 judge.

This is a Python port of the original TypeScript benchmark
[**kkang132/mellum-bench**](https://github.com/kkang132/mellum-bench) by [@kkang132](https://github.com/kkang132),
with the local model served by **vLLM** instead of llama.cpp. The methodology — tasks, arms, scoring,
cost accounting — is carried over unchanged; this port re-implements the orchestration in Python and
swaps the serving stack. The contract that governs the code is [`ARCHITECTURE.md`](./ARCHITECTURE.md);
read it before editing. See [Credits](#9-credits).

## 1. The question

The premise is practical: **you do not need a frontier model for the long tail of rudimentary work** —
enumeration, condensation, retrieval, light synthesis. A cheap, "smart enough" local model handles those;
a frontier model is wasted spend. The open question is not which arm is superior, but *where the two
cross*: for which task depth does frontier-planning with cheap local execution cease to suffice? Arm A's
workers are local, hence ≈ $0 at the margin; its only paid component is the advisor. Arm B pays frontier
rates throughout. Cost and quality are the two axes, and the crossover along the shallow→deep task
ordering is the object of interest.

## 2. Prerequisites

- Python ≥ 3.11 (for the benchmark client).
- Mellum2 served by **vLLM ≥ 0.22.1** — the release that added `MellumForCausalLM`. This requires a
  **CUDA GPU** (a single H100/A100, ≈ 29 GB at bf16, is plenty); see §3. The client (this benchmark)
  can run anywhere — including a Mac — and reaches the server via `MELLUM_UPSTREAM` (default
  `http://127.0.0.1:8000`); set it to the GPU host or an SSH tunnel.
- `claude` CLI, authenticated; used by the advisor and by Arm B. **These calls are paid.** Invoked
  directly by default; for wrapped/proxied auth set `CLAUDE_CMD` / `CLAUDE_PREFIX_ARGS` (see `.env.example`).
- Harness CLIs at pinned versions (installed by `scripts/setup.sh`): `codex`, `opencode`, `pi`.
  These are third-party agent CLIs the benchmark *drives* via subprocess; the Python rewrite changes the
  orchestration, not these tools.

## 3. Serving Mellum2 on vLLM

vLLM exposes an OpenAI-compatible server (`/v1/chat/completions`, `/v1/models`). Serve the Mellum2 weights
directly from Hugging Face — no GGUF conversion. **Run this on a CUDA GPU host** (Linux + NVIDIA). The
benchmark client then points `MELLUM_UPSTREAM` at it.

> **Mellum2 needs vLLM ≥ 0.22.1.** `MellumForCausalLM` support landed in the `v0.22.1` patch; earlier
> releases reject the architecture. On **Apple Silicon** there is currently *no* Metal-accelerated vLLM
> with Mellum support — the `vllm-metal` plugin is pinned to vLLM 0.13.0 — so the model must be served on
> a CUDA GPU. A from-source CPU build of 0.22.1 would load Mellum2 but is impractically slow for a 12B MoE.

```bash
pip install "vllm==0.22.1"

# Thinking variant (default). --served-model-name is the label the harnesses request; it MUST match
# MELLUM_MODEL. --reasoning-parser qwen3 separates the model's chain-of-thought from the answer.
vllm serve JetBrains/Mellum2-12B-A2.5B-Thinking \
  --host 0.0.0.0 --port 8000 \
  --served-model-name mellum2 \
  --reasoning-parser qwen3 \
  --max-model-len 32768          # full trained context is 131072; 32768 is a lighter KV-cache default
```

From the Mac client, reach a remote GPU host over an SSH tunnel and leave `MELLUM_UPSTREAM` at its default:

```bash
ssh -N -L 8000:127.0.0.1:8000 user@gpu-host   # now http://127.0.0.1:8000 is the remote vLLM
```

Mellum2-12B-A2.5B-Thinking is a mixture of experts (12 B total, ≈ 2.5 B active; 64 experts, 8 per token),
mixed sliding-window and full attention, trained context 131 072. It emits reasoning before its answer;
downstream parsing strips it (the `<answer>…</answer>` region is scored).

### Variant: Mellum2 Instruct (optional)

The benchmark can run against the **Instruct** sibling instead: same architecture, but it answers
directly with no reasoning trace (lower latency; no `<think>` to strip). Serve it in place of the
Thinking model and point the benchmark at it via `MELLUM_MODEL`:

```bash
vllm serve JetBrains/Mellum2-12B-A2.5B-Instruct \
  --host 0.0.0.0 --port 8000 \
  --served-model-name mellum2-instruct \
  --max-model-len 32768          # Instruct emits no reasoning trace, so no --reasoning-parser

export MELLUM_MODEL=mellum2-instruct   # on the client; default is the Thinking variant, `mellum2`
```

`MELLUM_MODEL` is a label routed to vLLM through the meter proxy; it MUST match the `--served-model-name`
you actually serve. The two recognised values, `mellum2` (Thinking) and `mellum2-instruct` (Instruct),
are registered in `config/providers/{codex.toml,pi.models.json,opencode.json}`.

## 4. Checkout and setup

```bash
git clone https://github.com/dtransposed/mellum-bench-py && cd mellum-bench-py
python3 -m venv .venv && source .venv/bin/activate   # or: uv venv && source .venv/bin/activate
pip install -e ".[dev]"      # project + pytest/pip-audit
bash scripts/setup.sh        # pinned harnesses (codex, opencode, pi) + vLLM + Pi provider config
```

`scripts/setup.sh` installs exact-pinned npm harnesses, the Python project, vLLM (skip with
`VLLM_SKIP=1`), and the Pi provider config. Harnesses reach Mellum2 through a metering proxy with a
dummy key only; no real secret enters a worker.

## 5. Running

```bash
pytest                       # offline: unit tests + security/supply-chain gate. Free.
pytest --cov=mellum_bench     # with coverage.
mellum-bench-smoke           # one local Mellum2 call per harness through the proxy. Free.
mellum-bench                 # the full benchmark. Paid: advisor + Arm B call Claude.
mellum-bench-profile         # per-harness latency decomposition (model vs harness). Free, local.
mellum-bench-rejudge         # re-score persisted answers with the judge only. Paid, but cheap.
pytest -m e2e                # the real-cost end-to-end run as a test.
```

(Equivalently: `python -m mellum_bench.bin.cli`, `…bin.smoke`, `…bin.profile`, `…bin.rejudge`.)

`mellum-bench` writes `results/report.json` and persists, under `results/work/<task>/<arm>/`, the advisor
plan, each worker stage, the final answer, Arm B's transcript, and the per-model usage map.

## 6. Output

One table over both arms, scored by both lenses, plus two verdicts (cost-efficiency; judge quality) and,
for each lens, the crossover task: the first point, shallow-to-deep, at which Arm B overtakes Arm A.

## 7. The five tasks

Chosen to span the two target capabilities across a shallow-to-deep gradient, each with a checkable
ground truth:

1. **t1, signatures** (context, shallow). List every exported function and class under `fixtures/repo/src`.
2. **t2, changelog** (summarisation, shallow). Summarise the changelog, covering every released version.
3. **t3, import-trace** (context, medium). Name the files importing `./auth` and the symbol each uses.
4. **t4, config-resolution** (context, deep). Determine the effective `log_level` across three documents
   under a stated precedence.
5. **t5, root-cause** (summarisation, deep). From logs and code, give the cause, effect, and fix of the
   login failures, and name the file and function at fault.

The escalation — enumeration, condensation, relational tracing, conflict resolution, causal synthesis —
is the axis along which a single cheap call ceases to suffice, which is exactly what the A-against-B
comparison probes. Each task carries a deterministic ground truth, so the anchor scores without a model
in the loop.

## 8. Known limitations

- The Opus 4.8 judge occasionally fails to emit structured output; affected scores are recorded as parse
  failures, not zeros, and excluded from means.
- `opencode`'s background server can bleed calls across pipeline stages, which inflates Arm A latency and
  confounds strict per-stage attribution.
- Results from a single run are directional, not definitive.

## 9. Credits

Inspired by and ported from the original TypeScript benchmark
[**mellum-bench**](https://github.com/kkang132/mellum-bench) by
[**@kkang132**](https://github.com/kkang132). The benchmark design — the two arms, the five
shallow→deep tasks, the dual deterministic/judge scoring, and the cost-efficiency crossover framing —
is theirs. This repository is an independent Python / vLLM re-implementation of that design.

Both projects are MIT-licensed; see [`LICENSE`](./LICENSE). Mellum2 is by
[JetBrains](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Thinking).
