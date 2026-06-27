# Results

The numbers below are the **reference run from the original TypeScript implementation**
([kkang132/mellum-bench](https://github.com/kkang132/mellum-bench); n = 1, Mellum2 on llama.cpp),
carried over because the methodology — tasks, arms, scoring, cost accounting — is identical in this
Python port. They are directional, not definitive. **Regenerate on your own stack**
(Python + vLLM) with `mellum-bench`; cost figures are reproducible, quality figures are directional.
Raw artefacts (`results/report.json`, transcripts) are not committed.

## Configuration

- One fair run: 1 regime × {A, B} × 5 tasks. Workers receive context inline; no tool-use.
- Pinned models: advisor, Arm B, and Arm B subagents on `claude-opus-4-7`; judge on `claude-opus-4-8`.
- Mellum2: `Mellum2-12B-A2.5B-Thinking`, context 32768. (This port serves it with vLLM; the reference
  run used llama.cpp. The model and flags are equivalent.)

## Headline

Both arms solved all five tasks (5/5 deterministic pass). Judged quality was a near-tie. The separation
is cost and speed.

| | Arm A (advisor + Mellum2) | Arm B (Claude + subagents) |
|---|---|---|
| Deterministic pass | 5/5 | 5/5 |
| Mean judge quality (clean) | ≈ 0.99 | ≈ 0.94 |
| Total cost (5 tasks) | $0.94 | $2.03 |
| Cost per solved task | **$0.19** | $0.41 |
| Latency per task | 107 s | **25 s** |

Arm A matched frontier quality at about 46% of the cost per outcome, and ran about four times slower.
**This is the thesis in one line: for the long tail of rudimentary, automatable work, a cheap "smart
enough" local model with a thin frontier plan delivers frontier-grade results at a fraction of the
spend.** The slowness is architectural (see below), not the model — and it is fixable.

## Per-task judge quality (0–1)

| Task (depth) | Arm A | Arm B |
|---|---|---|
| t1 signatures (shallow) | 1.00 | 0.97 |
| t2 changelog (shallow) | 0.97 | 0.90 |
| t3 import-trace (medium) | 1.00 | 0.95 |
| t4 config-resolution (deep) | 1.00 | ⚠ judge parse-fail |
| t5 root-cause (deep) | ⚠ judge parse-fail | 0.95 |

⚠ marks a judge call that failed to emit structured output. Such cells are excluded from the means. They
are not real zeros.

## Latency, decomposed

Arm A ran about 4.3× slower than Arm B *as built* (107 s vs 25 s per task). The cause is the pipeline's
shape, not the model. A single local Mellum call beats Arm B on four of five tasks (5–13 s vs 20–27 s);
only the heaviest task favours Arm B. Each pipeline stage is an agent loop, not a single call, so the
three stages multiply calls and re-ingest the corpus, in series, behind a Claude advisor round-trip. For
these tasks the pipeline is over-built: it costs latency and advisor spend without improving quality.

## Likely optimisation

The latency is the pipeline's shape, so the remedies are structural. In order of expected effect:

1. **Swap to the Instruct variant.** Likely the single largest win: reasoning-token volume dominates
   per-call latency. `MELLUM_MODEL=mellum2-instruct` (already wired in the provider configs) drops
   per-call Thinking tokens to near zero with little quality loss on these retrieval/summarisation tasks.
2. **Adaptive depth.** A single local call already matches the pipeline's quality at ~5–13 s. The advisor
   should choose depth: one call for retrieval/summarisation, the three-stage pipeline only for work that
   genuinely decomposes.
3. **Parallelise** independent gather/summarise sub-tasks; only the final synthesis must wait.
4. **Bound generation.** Cap reasoning and output tokens per call.
5. **Stop re-ingesting the corpus** at every stage; pass the prior stage's distilled output instead.
6. **Gate the advisor.** Omit the frontier planning round-trip on simple tasks.

## Caveats

- n = 1. Quality is directional. Numbers are from the reference (TypeScript/llama.cpp) run.
- The judge fails to emit structured output in a minority of calls (the two cells above).
- With the codex harness now on the Chat Completions wire API (vLLM), the original "codex `/v1/responses`
  tokens unmetered" blind spot is closed; re-profile to confirm on your stack.
