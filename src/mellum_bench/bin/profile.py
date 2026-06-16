"""Free per-harness latency profiler. Runs each harness standalone on each task, strictly serialised,
and separates model-busy time (union of upstream Mellum2 request intervals, from the proxy) from
harness overhead (wall - model). Includes a raw direct-to-Mellum2 baseline (the floor)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from ..backend.meter import MeterRecord, start_meter
from ..backend.server import is_up
from ..config import WORKER_MODEL
from ..harnesses.registry import HARNESSES
from ..harnesses.types import HarnessInput
from ..runner import UPSTREAM
from ..tasks import load_task_list, read_fixtures, render_corpus

ROOT = Path(__file__).resolve().parents[3]


def _union_ms(recs: list[MeterRecord]) -> float:
    """Total duration covered by the union of [start, start+len] intervals (ms)."""
    iv = sorted([(r.ts, r.ts + r.latency_ms) for r in recs])
    total = 0.0
    cur_s = cur_e = 0.0
    open_ = False
    for s, e in iv:
        if not open_:
            cur_s, cur_e, open_ = s, e, True
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    if open_:
        total += cur_e - cur_s
    return total


def _kill_stragglers() -> None:
    # Fixed argument arrays (not shell strings) avoid any command-injection surface.
    for name in ("opencode", "codex"):
        try:
            subprocess.run(["pkill", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


@dataclass
class Row:
    task: str
    runner: str
    wall_s: float
    model_s: float
    ovh_s: float
    calls: int
    comp: int


def main() -> None:
    if not is_up(UPSTREAM):
        print(f"Mellum2 not up at {UPSTREAM}", file=sys.stderr)
        sys.exit(1)

    dummy_key = os.environ.get("MELLUM_DUMMY_KEY", "local-dummy")
    timeout_ms = float(os.environ.get("PROFILE_TIMEOUT_MS", 200_000))
    meter = start_meter(port=8077, upstream=UPSTREAM)
    tasks = load_task_list(str(ROOT / "config" / "tasks.yaml"))
    rows: list[Row] = []

    def settle(quiet_ms: float = 2500, max_ms: float = 25000) -> None:
        # Kill any lingering harness server, then wait until the proxy is quiet (no new request for
        # `quiet_ms`). Run after each measurement so the next harness is uncontended.
        _kill_stragglers()
        start = time.monotonic()
        last = len(meter.records())
        quiet_since = time.monotonic()
        while (time.monotonic() - start) * 1000 < max_ms:
            time.sleep(0.7)
            n = len(meter.records())
            if n != last:
                last = n
                quiet_since = time.monotonic()
                _kill_stragglers()
            elif (time.monotonic() - quiet_since) * 1000 >= quiet_ms:
                return

    _kill_stragglers()  # clear anything left from a prior session before measuring

    try:
        for task in tasks:
            corpus = render_corpus(read_fixtures(task, str(ROOT)))
            prompt = f"{task.prompt.strip()}\n\n===== CORPUS =====\n{corpus}"

            # raw baseline: one direct call through the proxy
            before = len(meter.records())
            meter.set_context(task.id, "raw", "raw")
            t0 = time.monotonic()
            req = urllib.request.Request(
                "http://127.0.0.1:8077/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": WORKER_MODEL,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 4096,
                        "temperature": 0.6,
                    }
                ).encode(),
                headers={"content-type": "application/json", "authorization": f"Bearer {dummy_key}"},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_ms / 1000) as resp:
                    resp.read()
            except OSError as e:
                print(f"{task.id} / raw: error {e}", file=sys.stderr)
            wall = (time.monotonic() - t0) * 1000
            settle()
            recs = meter.records()[before:]
            m = _union_ms(recs)
            rows.append(Row(task.id, "raw", wall / 1000, m / 1000, (wall - m) / 1000, len(recs), sum(r.completion_tokens for r in recs)))

            for name, h in HARNESSES.items():
                before = len(meter.records())
                meter.set_context(task.id, "solo", name)
                t0 = time.monotonic()
                res = h.run(
                    HarnessInput(
                        prompt=task.prompt.strip(),
                        corpus=corpus,
                        drive_mode="constrained_text",
                        cwd=str(ROOT),
                        model=WORKER_MODEL,
                        proxy_url=meter.url,
                        dummy_key=dummy_key,
                        timeout_ms=timeout_ms,
                    )
                )
                wall = (time.monotonic() - t0) * 1000
                settle()
                recs = meter.records()[before:]
                m = _union_ms(recs)
                rows.append(Row(task.id, name, wall / 1000, m / 1000, (wall - m) / 1000, len(recs), sum(r.completion_tokens for r in recs)))
                print(
                    f"{task.id} / {name}: wall={wall / 1000:.1f}s model={m / 1000:.1f}s "
                    f"ovh={(wall - m) / 1000:.1f}s calls={len(recs)} ok={res.ok}"
                )
        _kill_stragglers()
    finally:
        meter.stop()

    print("\n=== per-runner averages (mean over 5 tasks) ===")
    print("runner     wall(s)  model(s)  harness-ovh(s)  calls  compTok  model%")
    for r in ("raw", "codex", "opencode", "pi"):
        rs = [x for x in rows if x.runner == r]
        if not rs:
            continue
        avg = lambda f: sum(f(x) for x in rs) / len(rs)  # noqa: E731
        wall, model, ovh = avg(lambda x: x.wall_s), avg(lambda x: x.model_s), avg(lambda x: x.ovh_s)
        pct = (model / wall * 100) if wall else 0
        print(
            f"{r:<10} {wall:6.1f}  {model:7.1f}  {ovh:13.1f}  "
            f"{avg(lambda x: x.calls):5.1f}  {avg(lambda x: x.comp):7.0f}  {pct:4.0f}%"
        )

    os.makedirs(ROOT / "results", exist_ok=True)
    with open(ROOT / "results" / "profile.json", "w", encoding="utf8") as f:
        json.dump([asdict(r) for r in rows], f, indent=2)


if __name__ == "__main__":
    main()
