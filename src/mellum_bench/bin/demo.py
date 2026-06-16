"""Single-task DEMO runner: take ONE task through BOTH arms with live, colorful narration and a
head-to-head verdict. REAL COST (advisor + Arm B + judge call Claude; Mellum2 workers are ~$0).

This is a presentation entrypoint at the top of the dependency graph — it drives the *real*
components (advisor, harnesses, arms, scoring, judge, metrics, meter), so what you watch is the
genuine benchmark path, just scoped to one task and dressed up for an audience. It does not change
any benchmark logic; selecting one task by id is config-driven selection, not behavioural branching.

Usage:
    python -m mellum_bench.bin.demo [--task t5-root-cause] [--color auto|always|never]

Env: MELLUM_UPSTREAM (vLLM URL), BENCH_TIMEOUT_MS, MELLUM_DUMMY_KEY, NO_COLOR / FORCE_COLOR.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

from ..arms.arm_a import arm_a
from ..arms.arm_b import arm_b
from ..arms.types import ArmContext, ArmEvent
from ..backend.meter import start_meter
from ..backend.server import is_up
from ..config import load_regimes
from ..metrics import TaskOutcome, aggregate, decide_winner, find_crossover
from ..scoring.deterministic import normalize_answer, score_deterministic
from ..scoring.judge import judge_answer
from ..tasks import load_task_list

REPO_ROOT = Path(__file__).resolve().parents[3]
PROXY_PORT = 8077
UPSTREAM = os.environ.get("MELLUM_UPSTREAM", "http://127.0.0.1:8000")
DEFAULT_TASK = "t5-root-cause"
WORKER_BINS = ("codex", "opencode", "pi")

# ───────────────────────── ANSI helpers (no dependency) ─────────────────────────
_C = {
    "reset": "\033[0m", "bold": "\033[1m", "dim": "\033[2m", "ital": "\033[3m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m", "blue": "\033[34m",
    "magenta": "\033[35m", "cyan": "\033[36m", "gray": "\033[90m",
    "bgblue": "\033[44m", "bgmag": "\033[45m",
}
_ENABLED = True  # resolved in main() from --color / tty / NO_COLOR / FORCE_COLOR.


def _resolve_color(mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return sys.stdout.isatty()


def c(text: str, *styles: str) -> str:
    if not _ENABLED or not styles:
        return text
    return "".join(_C[s] for s in styles) + text + _C["reset"]


def out(text: str = "") -> None:
    print(text, flush=True)


def rule(char: str = "─", color: str = "gray") -> None:
    out(c(char * 78, color))


def banner(title: str, subtitle: str = "") -> None:
    out()
    out(c(f"  {title}  ", "bold", "bgblue"))
    if subtitle:
        out(c(subtitle, "dim"))
    out()


def section(label: str, color: str = "cyan") -> None:
    out()
    out(c(f"━━ {label} ", "bold", color) + c("━" * max(0, 74 - len(label)), color))


def panel(title: str, body: str, color: str = "gray") -> None:
    """A simple boxed panel; wraps nothing (keeps source formatting), just frames it."""
    out(c("┌─ ", color) + c(title, "bold") + c(" " + "─" * max(0, 72 - len(title)), color))
    for line in (body or "").rstrip().splitlines() or [""]:
        out(c("│ ", color) + line)
    out(c("└" + "─" * 76, color))


def kv(key: str, value: str, vcolor: str = "bold") -> None:
    out(f"  {c(key + ':', 'dim'):<22} {c(value, vcolor)}")


def quality_bar(x: float, width: int = 28) -> str:
    filled = int(round(x * width))
    color = "green" if x >= 0.8 else "yellow" if x >= 0.5 else "red"
    return c("█" * filled, color) + c("░" * (width - filled), "gray") + f"  {c(f'{x:.2f}', color, 'bold')}"


# ───────────────────────── task-card helpers ─────────────────────────
def golden_facts(success) -> str:
    """Human-readable rendering of any SuccessSpec, so the audience sees what 'correct' means."""
    t = success.type
    if t in ("set_equals", "set_subset"):
        return ", ".join(success.golden)
    if t == "keywords_all":
        return ", ".join(success.required)
    if t == "pairs_all":
        return ", ".join(f"{p.file} → {p.symbol}" for p in success.required)
    if t == "value_and_source":
        return f"value = {success.value!r}, source mentions {success.source_keyword!r}"
    return str(success)


# ───────────────────────── per-arm live narration ─────────────────────────
def make_event_printer(arm_id: str):
    def on_event(ev: ArmEvent) -> None:
        if ev.kind == "plan":
            out(c("  ✓ ", "green") + c("Advisor plan ready", "bold") + c("  (Opus 4.7, plan-only)", "dim"))
            panel("PLAN", ev.detail or "(empty)", "blue")
        elif ev.kind == "stage_start":
            out(c("  ▶ ", "cyan") + f"stage {c(ev.label, 'bold')} " + c("running…", "dim"))
        elif ev.kind == "stage_done":
            if ev.detail:
                out(c("    ↳ ", "gray") + c(ev.detail, "dim", "ital"))
        elif ev.kind == "arm_b_start":
            out(c("  ▶ ", "magenta") + c(ev.label, "bold"))
        elif ev.kind == "arm_b_done":
            out(c("  ✓ ", "green") + c(ev.label, "dim"))

    return on_event


def show_models(models) -> None:
    if not models:
        return
    out("  " + c("models:", "dim"))
    for mid, u in models.items():
        out(
            f"    {c('•', 'gray')} {mid}  "
            + c(f"in {u.input_tokens} / out {u.output_tokens} tok, ${u.cost_usd:.4f}", "dim")
        )


# ───────────────────────── main flow ─────────────────────────
def _intro(regime, *, full: bool) -> None:
    pipeline_desc = " → ".join(f"{s.stage} ({s.harness})" for s in regime.pipeline)
    if full:
        banner(
            "MELLUM-BENCH · FULL BENCHMARK",
            "Cheap local AI model (on your own GPU) vs. paid Claude — all tasks, both arms, two lenses, crossover.",
        )
    else:
        banner(
            "MELLUM-BENCH · SINGLE-TASK DEMO",
            "Cheap local AI model (on your own GPU) vs. paid Claude — one task, both arms, two scoring lenses.",
        )
    out(c("How this works", "bold", "cyan"))
    out(f"  {c('Arm A', 'green', 'bold')}  a {c('cheap Opus 4.7 advisor', 'bold')} writes a short plan once, then a small "
        f"open-weights model")
    out(f"          ({c('Mellum2', 'bold')}, running locally on a GPU) does the actual work in three stages.")
    out(f"          The stages run through three off-the-shelf coding-agent CLIs — {c('codex', 'bold')}, "
        f"{c('opencode', 'bold')}, {c('pi', 'bold')} —")
    out(f"          each just steering the same local model for one step: {c(pipeline_desc, 'bold')}.")
    out(f"          The local model runs on your hardware, so the workers cost ~{c('$0', 'green', 'bold')}; only the advisor's plan is paid.")
    out(f"  {c('Arm B', 'magenta', 'bold')}  {c('headless Claude (Opus 4.7)', 'bold')}, the paid frontier model, does the whole task itself,")
    out(f"          spawning its own subagents. Paid throughout.")
    out()
    out(c("Two scoring lenses", "bold", "cyan"))
    out(f"  {c('Deterministic', 'bold')}  a plain {c('code check — no AI', 'bold')}: it verifies the answer literally contains the")
    out(f"                 required facts (the keywords/identifiers under {c('“must contain”', 'bold')} below). Same answer →")
    out(f"                 same score every time, so it's the reproducible {c('anchor / pass-fail gate', 'bold')}.")
    out(f"  {c('Judge', 'bold')}          {c('LLM-as-a-judge', 'bold')}: a separate {c('Opus 4.8', 'bold')} model reads the answer and grades it")
    out(f"                 {c('0–1', 'bold')} on how fully and correctly it solves the task — the headline {c('quality', 'bold')} metric.")
    if full:
        out()
        out(c("  Tasks run shallow→deep; at the end we report the ", "dim")
            + c("CROSSOVER", "bold", "blue")
            + c(" — the first depth where paid", "dim"))
        out(c("  Claude (Arm B) overtakes the cheap local pipeline (Arm A), separately for each lens.", "dim"))
    out()
    out(c("  ⚠  REAL COST: the advisor, Arm B, and the judge call Claude. The local Mellum2 workers are ~$0.", "yellow"))


def _preflight() -> int | None:
    """Returns an exit code on failure, or None when everything is ready."""
    section("Preflight", "cyan")
    if not is_up(UPSTREAM):
        out(c(f"  ✗ Mellum2 not reachable at {UPSTREAM}.", "red", "bold"))
        out(c("    Start vLLM (README §3) and/or set MELLUM_UPSTREAM, then re-run.", "dim"))
        return 1
    out(c("  ✓ ", "green") + f"Mellum2 upstream live at {c(UPSTREAM, 'bold')}")
    missing = [b for b in WORKER_BINS if shutil.which(b) is None]
    if missing:
        out(c(f"  ✗ Missing Arm A workers: {', '.join(missing)} — run scripts/setup.sh.", "red", "bold"))
        return 1
    out(c("  ✓ ", "green") + f"Workers on PATH: {c(', '.join(WORKER_BINS), 'bold')}")
    if shutil.which(os.environ.get("CLAUDE_CMD", "claude")) is None:
        out(c("  ✗ `claude` CLI not found (needed for advisor / Arm B / judge).", "red", "bold"))
        return 1
    out(c("  ✓ ", "green") + "Claude CLI present")
    return None


def _run_one_task(
    task, regime, meter, *, timeout_ms: float, dummy_key: str,
    narrate: bool = True, repeat_tag: str | None = None,
) -> list[TaskOutcome]:
    """Run a single task through both arms and return its two outcomes. With narrate=True the run is
    rendered live (task card, plan, stages, answers, judge rationale, head-to-head). With narrate=False
    it runs quietly (for variance repeats) — only scoring + persistence, no printing. The meter is
    shared across tasks/repeats by the caller so worker-token attribution spans the whole run.
    repeat_tag isolates persisted artifacts per repeat (e.g. "r2") so repeats don't clobber each other."""
    if narrate:
        section(f"Task · {task.id}", "cyan")
        kv("kind", task.kind)
        kv("depth", task.depth, "yellow" if task.depth == "deep" else "bold")
        kv("fixtures", ", ".join(task.fixtures))
        kv("must contain", golden_facts(task.success), "green")
        out()
        panel("PROMPT", " ".join(task.prompt.split()), "gray")

    work_root = REPO_ROOT / "results" / "work" / task.id
    if repeat_tag:
        work_root = work_root / repeat_tag

    outcomes: list[TaskOutcome] = []
    for arm, name, color in ((arm_a, "A", "green"), (arm_b, "B", "magenta")):
        if narrate:
            section(f"Arm {name} — {'advisor + Mellum2 workers' if name == 'A' else 'headless Claude + subagents'}", color)
        work = work_root / arm.id
        os.makedirs(work, exist_ok=True)
        ctx = ArmContext(
            cwd=str(work),
            repo_root=str(REPO_ROOT),
            proxy_url=meter.url,
            dummy_key=dummy_key,
            timeout_ms=timeout_ms,
            set_meter_context=meter.set_context,
            on_event=make_event_printer(arm.id) if narrate else None,
        )

        n_before = len(meter.records())
        res = arm.run(task, regime, ctx)
        worker_recs = meter.records()[n_before:]
        worker_tok = sum(r.prompt_tokens + r.completion_tokens for r in worker_recs)

        answer_region = normalize_answer(res.text)
        det = score_deterministic(res.text, task.success)
        judged = judge_answer(task, res.text, cwd=str(work), timeout_ms=timeout_ms)

        if narrate:
            out()
            if not res.ok:
                out(c(f"  ! arm reported not-ok: {res.detail}", "yellow"))
            panel("FINAL ANSWER (scored <answer> region)", answer_region or "(empty)", color)
            kv("latency", f"{res.latency_ms / 1000:.1f}s")
            kv("cost (charged to arm)", f"${res.usage.cost_usd:.4f}", "yellow")
            if name == "A":
                kv("worker tokens (metered)", f"{worker_tok} tok across {len(worker_recs)} calls → $0.00", "green")
            show_models(res.models)
            out()
            verdict = c(" PASS ", "bold", "green") if det.passed else c(" FAIL ", "bold", "red")
            out(f"  Deterministic anchor   {verdict} {c(det.detail, 'dim')}")
            out(f"  Judge quality          {quality_bar(judged.quality)}")
            if judged.rationale:
                panel("JUDGE RATIONALE (Opus 4.8)", " ".join(judged.rationale.split()), "gray")

        # persist (mirror runner's auditable layout) — always, even quietly, for audit
        _write(work / "answer.txt", res.text)
        if res.artifacts and res.artifacts.plan:
            _write(work / "plan.txt", res.artifacts.plan)
        if res.artifacts and res.artifacts.transcript:
            _write(work / "transcript.txt", res.artifacts.transcript)
        for s in (res.artifacts.stages if res.artifacts else []):
            _write(work / f"stage-{s.stage}-{s.harness}.txt", s.text)
        _write(work / "scores.json", json.dumps(
            {"pass": det.passed, "detail": det.detail, "quality": judged.quality,
             "rationale": judged.rationale, "costUsd": res.usage.cost_usd}, indent=2))

        outcomes.append(TaskOutcome(
            task_id=task.id, depth=task.depth, arm=arm.id, regime_id=regime.id,
            passed=det.passed, quality=judged.quality, cost_usd=res.usage.cost_usd,
            latency_ms=res.latency_ms, models=res.models,
        ))

    if narrate:
        _head_to_head(task, outcomes, regime.id)
    return outcomes


def run_demo(task_ids: list[str], *, timeout_ms: float, dummy_key: str, full: bool, repeat: int = 1) -> int:
    all_tasks = load_task_list(str(REPO_ROOT / "config" / "tasks.yaml"))
    by_id = {t.id: t for t in all_tasks}
    unknown = [tid for tid in task_ids if tid not in by_id]
    if unknown:
        out(c(f"Unknown task(s): {', '.join(unknown)}. Available: {', '.join(by_id)}", "red", "bold"))
        return 2
    wanted = set(task_ids)
    tasks = [t for t in all_tasks if t.id in wanted]  # keep config (shallow→deep) order
    regime = load_regimes(str(REPO_ROOT / "config" / "regimes.yaml"))[0]
    repeat = max(1, repeat)

    _intro(regime, full=full)
    if repeat > 1:
        out(c(f"  ↻ variance mode: each task runs {repeat}× per arm; reporting mean ± range.", "blue"))
    pf = _preflight()
    if pf is not None:
        return pf

    results_dir = REPO_ROOT / "results"
    meter = start_meter(port=PROXY_PORT, upstream=UPSTREAM, log_path=str(results_dir / "demo-meter.jsonl"))
    out()
    out(c("  ⚙ ", "gray") + f"metering proxy up on :{PROXY_PORT} — the single source of truth for worker tokens.")

    all_outcomes: list[TaskOutcome] = []
    # samples_by_task[task_id] = list over repeats of {"A": outcome, "B": outcome}
    samples_by_task: dict[str, list[dict[str, TaskOutcome]]] = {}
    try:
        for i, task in enumerate(tasks, 1):
            if len(tasks) > 1 or repeat > 1:
                out()
                rule("━", "blue")
                suffix = f" — {repeat}× for variance" if repeat > 1 else ""
                out(c(f"  ▕ TASK {i}/{len(tasks)} · {task.id} ({task.depth}){suffix}", "bold", "blue"))
            if repeat == 1:
                all_outcomes += _run_one_task(task, regime, meter, timeout_ms=timeout_ms, dummy_key=dummy_key)
            else:
                reps: list[dict[str, TaskOutcome]] = []
                for r in range(1, repeat + 1):
                    outs = _run_one_task(
                        task, regime, meter, timeout_ms=timeout_ms, dummy_key=dummy_key,
                        narrate=False, repeat_tag=f"r{r}",
                    )
                    d = {o.arm: o for o in outs}
                    reps.append(d)
                    all_outcomes += outs
                    oa, ob = d.get("A"), d.get("B")
                    out("   " + c(f"run {r}", "dim") + "  "
                        + _runmark("A", oa) + "   " + _runmark("B", ob))
                samples_by_task[task.id] = reps
                _task_variance(task, reps)
    finally:
        meter.stop()

    if repeat > 1:
        _variance_report(tasks, samples_by_task, regime.id, repeat)
    elif len(tasks) > 1:
        _full_report(tasks, all_outcomes, regime.id)

    out()
    out(c("  artifacts: ", "dim") + str(results_dir / "work"))
    return 0


def _runmark(name: str, o) -> str:
    """Compact one-run marker: 'A ✓ 0.78' colored by pass."""
    if o is None:
        return c(f"{name} —", "dim")
    mark = "✓" if o.passed else "✗"
    q = f"{o.quality:.2f}" if o.quality is not None else "n/a"
    return c(f"{name} {mark} {q}", "green" if o.passed else "red")


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _task_variance(task, reps: list[dict[str, TaskOutcome]]) -> None:
    """Per-task spread across repeats: pass fraction and quality mean[min–max] per arm."""
    out()
    for name, color in (("A", "green"), ("B", "magenta")):
        os_ = [r[name] for r in reps if r.get(name)]
        n = len(os_)
        passes = sum(1 for o in os_ if o.passed)
        qs = [o.quality for o in os_ if o.quality is not None]
        qstr = f"{_mean(qs):.2f} [{min(qs):.2f}–{max(qs):.2f}]" if qs else "n/a"
        out(f"   {c('Arm ' + name, color, 'bold')}  pass {c(f'{passes}/{n}', 'bold')}   "
            + f"quality {c(qstr, 'bold')}")


def _variance_report(tasks, samples_by_task: dict, regime_id: str, repeat: int) -> None:
    """Whole-run view WITH variance: per-task mean±range over repeats, totals, and a crossover computed
    on per-task MEAN quality (not a single noisy sample), plus how stable the per-task winner was."""
    out()
    out(c(f"  FULL BENCHMARK RESULTS · {repeat}× per task (mean ± range)  ", "bold", "bgmag"))

    section("Per task (pass fraction · quality mean[min–max] over repeats)", "blue")
    tw, dw, cw = 22, 9, 22
    out("  " + "task".ljust(tw) + "depth".ljust(dw)
        + c("Arm A".ljust(cw), "green", "bold") + c("Arm B".ljust(cw), "magenta", "bold")
        + c("B>A runs", "bold"))
    rule()

    # Per-task mean outcomes feed the robust crossover.
    mean_outcomes: list[TaskOutcome] = []
    for t in tasks:
        reps = samples_by_task.get(t.id, [])
        cell = {}
        bwins = 0
        for name in ("A", "B"):
            os_ = [r[name] for r in reps if r.get(name)]
            qs = [o.quality for o in os_ if o.quality is not None]
            passes = sum(1 for o in os_ if o.passed)
            mq = _mean(qs) if qs else 0.0
            cell[name] = f"{passes}/{len(os_)}  {mq:.2f}[{min(qs):.2f}-{max(qs):.2f}]" if qs else "n/a"
            mean_outcomes.append(TaskOutcome(
                task_id=t.id, depth=t.depth, arm=name, regime_id=regime_id,
                passed=(passes * 2 >= len(os_) and len(os_) > 0),  # majority-pass
                quality=mq if qs else None,
                cost_usd=_mean([o.cost_usd for o in os_]) if os_ else 0.0,
                latency_ms=_mean([o.latency_ms for o in os_]) if os_ else 0.0,
            ))
        for r in reps:  # how often did B beat A on quality across repeats?
            a, b = r.get("A"), r.get("B")
            if a and b and a.quality is not None and b.quality is not None and b.quality > a.quality:
                bwins += 1
        ck = "magenta" if bwins * 2 > len(reps) else "green" if bwins == 0 else "yellow"
        out("  " + t.id.ljust(tw) + c(t.depth.ljust(dw), "dim")
            + c(cell["A"].ljust(cw), "bold") + c(cell["B"].ljust(cw), "bold")
            + c(f"{bwins}/{len(reps)}", ck, "bold"))

    # Totals over ALL repeats (aggregate already means across every task-repeat sample).
    all_outcomes = [o for reps in samples_by_task.values() for r in reps for o in r.values()]
    aggs = {x.arm: x for x in aggregate(all_outcomes)}
    a, b = aggs.get("A"), aggs.get("B")
    if a and b:
        def sd(x: float) -> str:
            return "∞" if math.isinf(x) else f"{x:.1f}"
        section("Totals across all task-repeats", "blue")
        rows = [
            ("pass rate", f"{a.pass_count}/{a.n}", f"{b.pass_count}/{b.n}"),
            ("mean quality", f"{a.mean_quality:.2f}" if a.mean_quality is not None else "n/a",
             f"{b.mean_quality:.2f}" if b.mean_quality is not None else "n/a"),
            ("total cost", f"${a.total_cost_usd:.4f}", f"${b.total_cost_usd:.4f}"),
            ("mean latency", f"{a.mean_latency_ms/1000:.1f}s", f"{b.mean_latency_ms/1000:.1f}s"),
            ("success / $", sd(a.success_per_dollar), sd(b.success_per_dollar)),
            ("quality / $", sd(a.quality_per_dollar), sd(b.quality_per_dollar)),
        ]
        out("  " + "metric".ljust(tw) + c("Arm A".ljust(cw), "green", "bold") + c("Arm B", "magenta", "bold"))
        rule()
        for label, va, vb in rows:
            out("  " + c(label.ljust(tw), "dim") + va.ljust(cw) + vb)
        out()
        out(c("Verdict (on means)", "bold", "blue"))
        _verdict_line("Cost-efficiency (success/$)", decide_winner(regime_id, list(aggs.values()), "success_per_dollar"))
        qv = decide_winner(regime_id, list(aggs.values()), "quality_only")
        _verdict_line(f"Quality ({qv.metric}, headline)", qv)

    # Crossover computed on per-task MEAN quality / majority-pass — robust to single-sample noise.
    depth_order = [t.id for t in tasks]
    xp = find_crossover(mean_outcomes, depth_order, "pass")
    xq = find_crossover(mean_outcomes, depth_order, "quality")
    section("★ Crossover on means  (walking shallow → deep)", "blue")
    out(c(f"  computed on per-task means over {repeat} repeats (not a single sample):", "dim"))
    out(f"  {c('•', 'blue')} pass-rate lens:  "
        + (c(xp, "magenta", "bold") if xp else c("none — Arm A never bettered on pass/fail", "green")))
    out(f"  {c('•', 'blue')} quality lens:    "
        + (c(xq, "magenta", "bold") if xq else c("none — Arm A never bettered on quality", "green")))


def _head_to_head(task, outcomes: list[TaskOutcome], regime_id: str) -> None:
    section("Head-to-head", "blue")
    aggs = {a.arm: a for a in aggregate(outcomes)}
    a, b = aggs.get("A"), aggs.get("B")
    if not a or not b:
        out(c("  (incomplete — an arm did not produce an outcome)", "yellow"))
        return

    def sd(x: float) -> str:
        return "∞" if math.isinf(x) else f"{x:.1f}"

    def passfail(rate: float) -> tuple[str, str]:
        return ("PASS", "green") if rate else ("FAIL", "red")

    mq = lambda agg: f"{agg.mean_quality:.2f}" if agg.mean_quality is not None else "n/a"
    pa, pac = passfail(a.pass_rate)
    pb, pbc = passfail(b.pass_rate)
    # (label, rawA, colorA, rawB, colorB) — pad on RAW text, colorize after, so columns line up.
    rows = [
        ("deterministic", pa, pac, pb, pbc),
        ("judge quality", mq(a), "bold", mq(b), "bold"),
        ("cost", f"${a.total_cost_usd:.4f}", "yellow", f"${b.total_cost_usd:.4f}", "yellow"),
        ("latency", f"{a.mean_latency_ms/1000:.1f}s", "bold", f"{b.mean_latency_ms/1000:.1f}s", "bold"),
        ("success / $", sd(a.success_per_dollar), "bold", sd(b.success_per_dollar), "bold"),
        ("quality / $", sd(a.quality_per_dollar), "bold", sd(b.quality_per_dollar), "bold"),
    ]
    lw, vw = 16, 16

    def cell(raw: str, color: str) -> str:
        return c(raw.ljust(vw), color)

    out()
    out("  " + "metric".ljust(lw) + c("Arm A".ljust(vw), "green", "bold") + c("Arm B", "magenta", "bold"))
    rule()
    for label, va, ca, vb, cb in rows:
        out("  " + c(label.ljust(lw), "dim") + cell(va, ca) + cell(vb, cb))

    cost_v = decide_winner(regime_id, list(aggs.values()), "success_per_dollar")
    qual_v = decide_winner(regime_id, list(aggs.values()), "quality_only")
    out()
    out(c("Verdict", "bold", "blue"))
    _verdict_line("Cost-efficiency (deterministic)", cost_v)
    _verdict_line(f"Quality ({qual_v.metric}, headline)", qual_v)
    out()
    depth_note = {
        "shallow": "Shallow task: the frugal arm usually holds its own — watch Arm A win on cost.",
        "medium": "Medium depth: this is near the crossover — cross-file reasoning starts to favour Arm B.",
        "deep": "Deep task: correlating sources + causal reasoning is where frontier Claude tends to pull ahead on quality, while Arm A keeps the cost edge at ~$0 workers.",
    }[task.depth]
    out(c("  ◦ ", "blue") + c(depth_note, "ital"))


def _verdict_line(label: str, v) -> None:
    wc = "green" if v.winner == "A" else "magenta"
    out(f"  {c('•', wc)} {label}: {c('Arm ' + v.winner, wc, 'bold')} "
        + c(f"(A={v.values['A']:.2f}  B={v.values['B']:.2f})", "dim"))


def _full_report(tasks, outcomes: list[TaskOutcome], regime_id: str) -> None:
    """The whole-run view a single task can't give: per-task matrix, totals, verdicts, and the
    shallow→deep crossover on each lens."""
    out()
    out(c(" " * 2 + " FULL BENCHMARK RESULTS " + " " * 2, "bold", "bgmag"))

    by = {(o.task_id, o.arm): o for o in outcomes}
    tw, dw, cw = 22, 9, 14  # task col wide enough for the longest id (t4-config-resolution)

    def acell(o) -> str:
        if o is None:
            return c("—".ljust(cw), "dim")
        mark = "✓" if o.passed else "✗"
        q = f"{o.quality:.2f}" if o.quality is not None else "n/a"
        return c(f"{mark} {q}".ljust(cw), "green" if o.passed else "red")

    section("Per task (✓/✗ = deterministic gate · number = judge quality)", "blue")
    out("  " + "task".ljust(tw) + "depth".ljust(dw)
        + c("Arm A".ljust(cw), "green", "bold") + c("Arm B".ljust(cw), "magenta", "bold")
        + c("quality", "bold"))
    rule()
    for t in tasks:
        a, b = by.get((t.id, "A")), by.get((t.id, "B"))
        qa = a.quality if a else None
        qb = b.quality if b else None
        if qa is None or qb is None:
            win, wc = "—", "dim"
        elif qb > qa:
            win, wc = "B ▸", "magenta"
        elif qa > qb:
            win, wc = "A ▸", "green"
        else:
            win, wc = "tie", "dim"
        out("  " + t.id.ljust(tw) + c(t.depth.ljust(dw), "dim") + acell(a) + acell(b) + c(win, wc, "bold"))

    # ── totals ──
    aggs = {x.arm: x for x in aggregate(outcomes)}
    a, b = aggs.get("A"), aggs.get("B")
    if not a or not b:
        out(c("\n  (incomplete — an arm did not produce outcomes)", "yellow"))
        return

    def sd(x: float) -> str:
        return "∞" if math.isinf(x) else f"{x:.1f}"

    mq = lambda agg: f"{agg.mean_quality:.2f}" if agg.mean_quality is not None else "n/a"
    rows = [
        ("pass rate", f"{a.pass_count}/{a.n}", "bold", f"{b.pass_count}/{b.n}", "bold"),
        ("mean quality", mq(a), "bold", mq(b), "bold"),
        ("total cost", f"${a.total_cost_usd:.4f}", "yellow", f"${b.total_cost_usd:.4f}", "yellow"),
        ("mean latency", f"{a.mean_latency_ms/1000:.1f}s", "bold", f"{b.mean_latency_ms/1000:.1f}s", "bold"),
        ("success / $", sd(a.success_per_dollar), "bold", sd(b.success_per_dollar), "bold"),
        ("quality / $", sd(a.quality_per_dollar), "bold", sd(b.quality_per_dollar), "bold"),
    ]
    section("Totals across all tasks", "blue")
    out("  " + "metric".ljust(tw) + c("Arm A".ljust(cw), "green", "bold") + c("Arm B", "magenta", "bold"))
    rule()
    for label, va, ca, vb, cb in rows:
        out("  " + c(label.ljust(tw), "dim") + c(va.ljust(cw), ca) + c(vb, cb))

    # ── verdicts ──
    out()
    out(c("Verdict", "bold", "blue"))
    _verdict_line("Cost-efficiency (success/$)", decide_winner(regime_id, list(aggs.values()), "success_per_dollar"))
    qv = decide_winner(regime_id, list(aggs.values()), "quality_only")
    _verdict_line(f"Quality ({qv.metric}, headline)", qv)

    # ── crossover (the headline of a full run) ──
    depth_order = [t.id for t in tasks]
    xp = find_crossover(outcomes, depth_order, "pass")
    xq = find_crossover(outcomes, depth_order, "quality")
    section("★ Crossover  (walking shallow → deep)", "blue")
    out(c("  the first task where Arm B (paid Claude) overtakes Arm A (cheap local):", "dim"))
    out(f"  {c('•', 'blue')} pass-rate lens:  "
        + (c(xp, "magenta", "bold") if xp else c("none — Arm A never bettered on pass/fail", "green")))
    out(f"  {c('•', 'blue')} quality lens:    "
        + (c(xq, "magenta", "bold") if xq else c("none — Arm A never bettered on quality", "green")))


def _write(path, content: str) -> None:
    with open(path, "w", encoding="utf8") as f:
        f.write(content)


def main() -> None:
    global _ENABLED
    parser = argparse.ArgumentParser(description="Colourful mellum-bench runner (PAID).")
    parser.add_argument("--task", default=DEFAULT_TASK, help=f"single task id (default {DEFAULT_TASK})")
    parser.add_argument("--all", action="store_true", help="run the FULL benchmark: every task, both arms, + crossover")
    parser.add_argument("--repeat", type=int, default=1, metavar="N",
                        help="run each task N× per arm and report mean ± range (variance mode). N>1 multiplies cost.")
    parser.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    args = parser.parse_args()
    _ENABLED = _resolve_color(args.color)

    if args.all:
        all_tasks = load_task_list(str(REPO_ROOT / "config" / "tasks.yaml"))
        task_ids = [t.id for t in all_tasks]
    else:
        task_ids = [args.task]

    try:
        code = run_demo(
            task_ids,
            timeout_ms=float(os.environ.get("BENCH_TIMEOUT_MS", 300_000)),
            dummy_key=os.environ.get("MELLUM_DUMMY_KEY", "local-dummy"),
            full=args.all,
            repeat=args.repeat,
        )
    except KeyboardInterrupt:
        out(c("\nInterrupted.", "yellow"))
        code = 130
    except Exception as e:  # noqa: BLE001 — top-level entrypoint
        out(c(f"demo failed: {e}", "red", "bold"))
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
