#!/usr/bin/env bash
# Start SteelGuard AI. Creates the Python environment on first run.
set -e
cd "$(dirname "$0")/.."
# Prefer an explicit path, then this workspace's shared environment, then a
# normal project-local .venv so the script also works on another machine.
if [ -n "${STEELGUARD_VENV:-}" ]; then
  VENV="$STEELGUARD_VENV"
elif [ -x /home/ubuntu/.venvs/steelguard/bin/python ]; then
  VENV="/home/ubuntu/.venvs/steelguard"
else
  VENV="$PWD/.venv"
fi
if [ ! -x "$VENV/bin/python" ]; then
  echo "Creating Python environment in $VENV ..."
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q -r requirements.txt
fi
exec "$VENV/bin/python" app.py
