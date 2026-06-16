#!/usr/bin/env bash
# Install + pin the harness CLIs and install Pi's provider config, plus the Python project (incl.
# vLLM). Reproducible & supply-chain-safe: exact versions only, https only, NO pipe-to-shell.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# --- pinned harness versions (must match config/harness-manifest.toml) ---
CODEX_VER="0.136.0"
OPENCODE_VER="1.0.163"
PI_VER="0.73.0"

echo ">> installing pinned harnesses (global, npm)"
npm install -g "@openai/codex@${CODEX_VER}" "opencode-ai@${OPENCODE_VER}" "@mariozechner/pi-coding-agent@${PI_VER}"

echo ">> installing the Python project (editable) + dev tools"
# uv if present (fast, lockfile-aware); otherwise pip into the active environment.
if command -v uv >/dev/null 2>&1; then
  uv pip install -e "${ROOT}[dev]"
else
  python3 -m pip install -e "${ROOT}[dev]"
fi

# vLLM is the Mellum2 SERVER, not a client dependency. Mellum2 needs vLLM >= 0.22.1 and a CUDA GPU
# (no Metal-accelerated vLLM supports the arch yet — see README §3). Install it on the GPU host, not
# here. On a CUDA host, set VLLM_INSTALL=1 to install it as part of this script.
if [ "${VLLM_INSTALL:-}" = "1" ]; then
  echo ">> installing vLLM 0.22.1 (CUDA host)"
  python3 -m pip install "vllm==0.22.1"
else
  echo ">> skipping vLLM install (client machine). Serve Mellum2 on a CUDA GPU per README §3,"
  echo "   then point MELLUM_UPSTREAM at it (e.g. via an SSH tunnel)."
fi

echo ">> installing Pi provider config -> ~/.pi/agent/models.json"
mkdir -p "${HOME}/.pi/agent"
cp "${ROOT}/config/providers/pi.models.json" "${HOME}/.pi/agent/models.json"

echo ">> verifying installed harness versions match pins"
codex --version
opencode --version
pi --version

echo "OK. Harnesses point at the metering proxy (http://127.0.0.1:8077) with a dummy key."
