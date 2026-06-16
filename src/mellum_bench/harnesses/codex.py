"""Codex adapter. Custom OpenAI-compatible provider supplied via `-c` config overrides at call time
(see config/providers/codex.toml). `codex exec` is non-interactive."""

from __future__ import annotations

from ..config import RunResult, zero_usage
from .extract import extract_text
from .run import run_cli, worker_env
from .types import HarnessInput


class _Codex:
    name = "codex"

    def run(self, input: HarnessInput) -> RunResult:
        prompt = (
            f"{input.prompt}\n\nDo not use any tools. Use only the corpus below.\n\n"
            f"===== CORPUS =====\n{input.corpus}"
            if input.drive_mode == "constrained_text"
            else input.prompt
        )

        sandbox = "workspace-write" if input.drive_mode == "agentic" else "read-only"
        args = [
            "exec",
            "-c", "model_provider=mellum",
            "-c", f"model={input.model}",
            "-c", 'model_providers.mellum.name="Mellum2"',
            "-c", f'model_providers.mellum.base_url="{input.proxy_url}/v1"',
            # codex >=0.136 dropped wire_api="chat"; use the Responses API (vLLM serves /v1/responses).
            # The meter can't parse Responses-API `usage`, so codex worker token counts are not
            # captured — acceptable because Mellum2 is priced at 0 (ARCHITECTURE §7); latency is
            # still metered and cost is unaffected.
            "-c", 'model_providers.mellum.wire_api="responses"',
            "-c", 'model_providers.mellum.env_key="MELLUM_DUMMY_KEY"',
            "-c", 'approval_policy="never"',
            "-c", f'sandbox_mode="{sandbox}"',
            "--skip-git-repo-check",
            prompt,
        ]

        r = run_cli(
            "codex", args, cwd=input.cwd, env=worker_env(input.dummy_key), timeout_ms=input.timeout_ms
        )
        ok = r.code == 0 and not r.timed_out
        return RunResult(
            text=extract_text(r.stdout),
            usage=zero_usage(),
            latency_ms=r.latency_ms,
            ok=ok,
            error=None if ok else ("timeout" if r.timed_out else r.stderr[:500]),
        )


codex = _Codex()
