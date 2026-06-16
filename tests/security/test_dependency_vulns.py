"""Dependency vulnerability gate (ARCHITECTURE.md §8). Python equivalent of the osv-scanner/npm-audit
gate: pip-audit must report no known advisories for the project's pinned dependencies.

Skips when pip-audit is unavailable or has no network, so the offline default run stays green; the
gate is enforced wherever pip-audit + network are present (CI, `scripts/setup.sh` installs it).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _project_requirements() -> list[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return list(data["project"].get("dependencies", []))


def test_pip_audit_reports_no_vulnerabilities(tmp_path):
    if shutil.which("pip-audit") is None:
        pytest.skip("pip-audit not installed; run scripts/setup.sh")

    req = tmp_path / "requirements.txt"
    req.write_text("\n".join(_project_requirements()) + "\n")

    try:
        proc = subprocess.run(
            ["pip-audit", "-r", str(req), "--format", "json"],
            capture_output=True,
            text=True,
            timeout=180,
        )
    except (subprocess.TimeoutExpired, OSError):
        pytest.skip("pip-audit could not run (offline?)")

    # pip-audit exits non-zero when vulns are found; JSON is still on stdout.
    if not proc.stdout.strip():
        # Empty stdout usually means a resolution/network error, not a clean run.
        pytest.skip(f"pip-audit produced no report (offline?): {proc.stderr[:200]}")

    report = json.loads(proc.stdout)
    deps = report.get("dependencies", report) if isinstance(report, dict) else report
    offenders = [d for d in deps if d.get("vulns")]
    assert offenders == [], f"pip-audit found vulnerabilities: {offenders}"
