#!/usr/bin/env bash
# Simple helper script to recreate the Python 3.11 venv and
# install project requirements using the pinned numeric stack.

set -euo pipefail

ENV_NAME="${1:-flasking_py311}"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "Project root: $ROOT_DIR"
echo "Target venv: $ENV_NAME (Python: $PYTHON_BIN)"

if [ -d "$ENV_NAME" ]; then
  echo "Environment '$ENV_NAME' already exists. Rename or delete it manually if you want a clean rebuild." >&2
  echo "Example: mv $ENV_NAME ${ENV_NAME}_broken" >&2
  exit 1
fi

echo "Creating virtual environment..."
"$PYTHON_BIN" -m venv "$ENV_NAME"

PYTHON="$ROOT_DIR/$ENV_NAME/bin/python"

echo "Upgrading pip..."
"$PYTHON" -m pip install --upgrade pip

echo "Installing requirements from requirements.txt..."
"$PYTHON" -m pip install -r requirements.txt

echo "✅ Environment '$ENV_NAME' created and dependencies installed."
echo "To activate it in bash/zsh:"
echo "  source ./$ENV_NAME/bin/activate"