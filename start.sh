#!/usr/bin/env bash
# One-command launcher for MMVII Studio (macOS / Linux).
# Bootstraps a local .venv on first run so photogrammetry users don't have to manage Python.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"

if [[ ! -x "$PY" ]]; then
    echo "MMVII Studio: first-time setup (creating local Python environment)..."
    if command -v uv >/dev/null 2>&1; then
        uv venv "$VENV"
        uv pip install --python "$PY" -e "$ROOT"
    elif command -v python3 >/dev/null 2>&1; then
        python3 -m venv "$VENV"
        "$PY" -m pip install --upgrade pip
        "$PY" -m pip install -e "$ROOT"
    else
        echo "Error: Python 3.10+ (or uv) is required to run MMVII Studio from source." >&2
        echo "Install Python from https://www.python.org/downloads/ or use the Briefcase installer." >&2
        exit 1
    fi
fi

exec "$PY" -m mmvii_studio "$@"
