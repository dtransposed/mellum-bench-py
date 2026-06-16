import importlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTRUCT = "mellum2-instruct"


class TestInstructWiredInProviders:
    def test_opencode_registers_the_instruct_model(self):
        cfg = json.loads((ROOT / "config" / "providers" / "opencode.json").read_text())
        assert INSTRUCT in cfg["provider"]["mellum"]["models"]

    def test_pi_registers_the_instruct_model(self):
        cfg = json.loads((ROOT / "config" / "providers" / "pi.models.json").read_text())
        ids = [m["id"] for m in cfg["providers"]["mellum"]["models"]]
        assert INSTRUCT in ids

    def test_codex_provider_references_the_instruct_label(self):
        toml = (ROOT / "config" / "providers" / "codex.toml").read_text()
        assert INSTRUCT in toml


class TestMellumModelSelection:
    def test_worker_model_honors_env(self, monkeypatch):
        monkeypatch.setenv("MELLUM_MODEL", INSTRUCT)
        import mellum_bench.config as config

        try:
            importlib.reload(config)
            assert config.WORKER_MODEL == INSTRUCT
        finally:
            monkeypatch.delenv("MELLUM_MODEL", raising=False)
            importlib.reload(config)


class TestHarnessRunsWithInstructModel:
    def test_codex_forwards_instruct_model_and_reports_ok(self, monkeypatch):
        import mellum_bench.harnesses.codex as codex_mod
        from mellum_bench.harnesses.run import CliResult
        from mellum_bench.harnesses.types import HarnessInput

        captured: dict = {}

        def fake_run_cli(_bin, args, **kw):
            captured["args"] = args
            return CliResult(stdout="done", stderr="", code=0, latency_ms=1, timed_out=False)

        monkeypatch.setattr(codex_mod, "run_cli", fake_run_cli)

        res = codex_mod.codex.run(
            HarnessInput(
                prompt="summarize",
                corpus="corpus",
                drive_mode="constrained_text",
                cwd=str(ROOT),
                model=INSTRUCT,
                proxy_url="http://127.0.0.1:8077",
                dummy_key="dummy",
                timeout_ms=1000,
            )
        )

        assert res.ok is True
        assert f"model={INSTRUCT}" in captured["args"]
