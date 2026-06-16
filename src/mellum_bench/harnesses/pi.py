"""Pi (pi.dev) adapter. Cleanest custom-provider story: provider defined in ~/.pi/agent/models.json
(installed by setup.sh). `--no-tools` gives constrained_text mode; an allowlist gives agentic."""

from __future__ import annotations

from ..config import RunResult, zero_usage
from .extract import extract_text
from .run import run_cli, worker_env
from .types import HarnessInput


class _Pi:
    name = "pi"

    def run(self, input: HarnessInput) -> RunResult:
        prompt = (
            f"{input.prompt}\n\n===== CORPUS =====\n{input.corpus}"
            if input.drive_mode == "constrained_text"
            else input.prompt
        )

        args = [
            "--print",
            "--mode", "json",
            "--no-session",
            "--provider", "mellum",
            "--model", input.model,
        ]
        if input.drive_mode == "constrained_text":
            args.append("--no-tools")
        else:
            args += ["--tools", "read,bash,list"]
        args.append(prompt)

        r = run_cli(
            "pi", args, cwd=input.cwd, env=worker_env(input.dummy_key), timeout_ms=input.timeout_ms
        )
        ok = r.code == 0 and not r.timed_out
        return RunResult(
            text=extract_text(r.stdout),
            usage=zero_usage(),  # local model: $0; tokens come from the metering proxy
            latency_ms=r.latency_ms,
            ok=ok,
            error=None if ok else ("timeout" if r.timed_out else r.stderr[:500]),
        )


pi = _Pi()
