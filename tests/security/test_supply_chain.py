"""Supply-chain gate (ARCHITECTURE.md §8), adapted from the TS project to Python's dependency model.

The Node project pinned exact versions + integrity hashes in package-lock.json. Here the equivalent
invariants are: every pyproject dependency is exact-pinned (no floating ranges), the harness CLIs (if
installed) match their version pins, setup.sh never pipes a download into a shell, and secrets are
git-ignored.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXACT = re.compile(r"^[A-Za-z0-9_.-]+==\d+\.\d+\.\d+(?:[-.][0-9A-Za-z.]+)?$")


def _all_deps() -> list[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    proj = data["project"]
    deps = list(proj.get("dependencies", []))
    for group in proj.get("optional-dependencies", {}).values():
        deps += group
    return deps


@pytest.mark.parametrize("spec", _all_deps())
def test_dependencies_are_exact_pinned(spec):
    assert EXACT.match(spec), f"{spec} must be exact (name==X.Y.Z), not a range/latest"


class TestSetupScriptSafety:
    body = (ROOT / "scripts" / "setup.sh").read_text()

    def test_no_pipe_to_shell(self):
        assert not re.search(r"(curl|wget)[^\n]*\|\s*(sudo\s+)?(sh|bash)", self.body)

    def test_only_https_external_urls(self):
        bad = re.findall(r"http://(?!127\.0\.0\.1|localhost)[^\s\"')]+", self.body)
        assert bad == [], ", ".join(bad)


class TestSecretsGitIgnored:
    def test_gitignore_excludes_env(self):
        assert re.search(r"^\.env$", (ROOT / ".gitignore").read_text(), flags=re.MULTILINE)


class TestHarnessVersionsMatchManifest:
    """If a harness CLI is installed, its version MUST equal the pin. Skips when absent so the
    offline unit suite is green without the (npm-installed) harnesses present."""

    manifest = (ROOT / "config" / "harness-manifest.toml").read_text()

    def _pin(self, section: str) -> str:
        m = re.search(rf'\[{section}\][^\[]*version\s*=\s*"([^"]+)"', self.manifest, flags=re.DOTALL)
        assert m, f"no version pin for [{section}]"
        return m.group(1)

    @pytest.mark.parametrize("section,bin", [("codex", "codex"), ("opencode", "opencode"), ("pi", "pi")])
    def test_installed_version_matches_pin(self, section, bin):
        if shutil.which(bin) is None:
            pytest.skip(f"{bin} not installed; run scripts/setup.sh")
        out = subprocess.run([bin, "--version"], capture_output=True, text=True)
        combined = (out.stdout or "") + (out.stderr or "")
        m = re.search(r"(\d+\.\d+\.\d+)", combined)
        assert m, f"could not read {bin} version"
        assert m.group(1) == self._pin(section)
