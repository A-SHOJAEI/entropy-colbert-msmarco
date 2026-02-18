#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${1:-.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "error: $PYTHON_BIN not found" >&2
  exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
  "$PYTHON_BIN" -m venv --without-pip "$VENV_DIR"
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "error: virtualenv python missing at $VENV_DIR/bin/python" >&2
  exit 1
fi

if [ ! -x "$VENV_DIR/bin/pip" ]; then
  TMP_GET_PIP="$(mktemp)"
  trap 'rm -f "$TMP_GET_PIP"' EXIT
  curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$TMP_GET_PIP"
  "$VENV_DIR/bin/python" "$TMP_GET_PIP" --disable-pip-version-check
  rm -f "$TMP_GET_PIP"
  trap - EXIT
fi

"$VENV_DIR/bin/pip" install --upgrade pip setuptools wheel
