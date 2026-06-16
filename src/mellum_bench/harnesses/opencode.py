"""opencode adapter. Provider defined in config/providers/opencode.json (passed via OPENCODE_CONFIG).
`opencode run -m <provider>/<model> <prompt>` is non-interactive."""

from __future__ import annotations

from pathlib import Path

from ..config import RunResult, zero_usage
from .extract import extract_text
from .run import run_cli, worker_env
from .types import HarnessInput

_REPO_ROOT = Path(__file__).resolve().parents[3]
_OPENCODE_CONFIG = str(_REPO_ROOT / "config" / "providers" / "opencode.json")


class _OpenCode:
    name = "opencode"

    def run(self, input: HarnessInput) -> RunResult:
        prompt = (
            f"{input.prompt}\n\nUse only the corpus below; do not call tools.\n\n"
            f"===== CORPUS =====\n{input.corpus}"
            if input.drive_mode == "constrained_text"
            else input.prompt
        )

        # opencode `run` takes the message positionally; --format json emits raw events.
        args = ["run", "-m", f"mellum/{input.model}", "--format", "json", prompt]

        r = run_cli(
            "opencode",
            args,
            cwd=input.cwd,
            env=worker_env(input.dummy_key, {"OPENCODE_CONFIG": _OPENCODE_CONFIG}),
            timeout_ms=input.timeout_ms,
        )
        ok = r.code == 0 and not r.timed_out
        return RunResult(
            text=extract_text(r.stdout),
            usage=zero_usage(),
            latency_ms=r.latency_ms,
            ok=ok,
            error=None if ok else ("timeout" if r.timed_out else r.stderr[:500]),
        )


opencode = _OpenCode()
