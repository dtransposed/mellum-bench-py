"""FREE smoke test: meter proxy + one local Mellum2 call per harness (no Claude). Proves the
harness -> proxy -> vLLM path and that the proxy captures token usage."""

from __future__ import annotations

import json
import os
import sys

from ..backend.meter import start_meter
from ..backend.server import is_up
from ..config import WORKER_MODEL
from ..harnesses.registry import HARNESSES
from ..harnesses.types import HarnessInput
from ..runner import UPSTREAM


def main() -> None:
    if not is_up(UPSTREAM):
        print(f"Mellum2 not up at {UPSTREAM}; start vLLM first.", file=sys.stderr)
        sys.exit(1)

    meter = start_meter(port=8077, upstream=UPSTREAM)
    dummy_key = os.environ.get("MELLUM_DUMMY_KEY", "local-dummy")
    only = sys.argv[1] if len(sys.argv) > 1 else None  # optional: smoke just one harness

    try:
        for name, h in HARNESSES.items():
            if only and name != only:
                continue
            meter.set_context("smoke", "smoke", name)
            res = h.run(
                HarnessInput(
                    prompt="Reply with exactly the two characters: ok",
                    corpus="",
                    drive_mode="constrained_text",
                    cwd=os.getcwd(),
                    model=WORKER_MODEL,
                    proxy_url=meter.url,
                    dummy_key=dummy_key,
                    timeout_ms=120_000,
                )
            )
            print(f"\n[{name}] ok={res.ok} latency={res.latency_ms:.0f}ms")
            print(f"  text: {json.dumps((res.text or '')[:160])}")
            if res.error:
                print(f"  error: {res.error[:200]}")

        recs = meter.records()
        print(f"\nmeter captured {len(recs)} upstream request(s):")
        for r in recs:
            print(
                f"  {r.harness} {r.path} prompt={r.prompt_tokens} "
                f"completion={r.completion_tokens} {r.latency_ms:.0f}ms"
            )
    finally:
        meter.stop()


if __name__ == "__main__":
    main()
