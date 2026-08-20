#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${OPENAI_API_KEY:-}" ]] && command -v secret-tool >/dev/null; then
  OPENAI_API_KEY="$(secret-tool lookup service openai project neuralcad-edit || true)"
fi
test -n "${OPENAI_API_KEY:-}" || {
  echo "OPENAI_API_KEY is not configured; set it in the environment or store it in the GNOME Keyring" >&2
  exit 2
}
export OPENAI_API_KEY

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd -- "$REPOSITORY_ROOT"

if [[ -n "${NEURALCAD_PYTHON:-}" ]]; then
  exec "$NEURALCAD_PYTHON" -m src.cad_workbench.openai_cli "$@"
elif [[ -x "$REPOSITORY_ROOT/.venv/bin/python" ]]; then
  exec "$REPOSITORY_ROOT/.venv/bin/python" -m src.cad_workbench.openai_cli "$@"
elif command -v uv >/dev/null; then
  exec uv run python -m src.cad_workbench.openai_cli "$@"
else
  echo "No Python runtime found; set NEURALCAD_PYTHON, create .venv, or install uv" >&2
  exit 2
fi
