#!/usr/bin/env bash
# StretchLab launcher for macOS (also works on Linux).
# Uses its own virtual environment .venv-macos (.venv-linux on Linux) next to this file,
# never shared with Windows (see run_stretchlab.bat). Creates it and installs the
# requirements on first run, and re-installs when requirements.txt changes.
# Override the location with:  STRETCHLAB_VENV=/some/where ./run_stretchlab.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

case "$(uname -s)" in
  Darwin) PLATFORM=macos ;;
  *)      PLATFORM=linux ;;
esac
VENV="${STRETCHLAB_VENV:-$HERE/.venv-$PLATFORM}"
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
  # pick the newest Python >= 3.10 (Homebrew, python.org or system)
  BASE=""
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 &&
       "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
      BASE="$c"; break
    fi
  done
  if [ -z "$BASE" ]; then
    echo "[StretchLab] Python 3.10+ not found. Install it, e.g.: brew install python@3.12" >&2
    exit 1
  fi
  echo "[StretchLab] Creating $PLATFORM virtual environment in $VENV (using $BASE) ..."
  "$BASE" -m venv "$VENV"
fi

if ! cmp -s "$HERE/requirements.txt" "$VENV/requirements.installed" 2>/dev/null; then
  echo "[StretchLab] Installing requirements ..."
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r "$HERE/requirements.txt"
  # Apple Silicon: torch brings the Metal (MPS) GPU for full-resolution export
  if [ "$PLATFORM" = macos ] && [ "$(uname -m)" = arm64 ]; then
    echo "[StretchLab] Installing torch for the Apple GPU (MPS) ..."
    "$PY" -m pip install torch || echo "[StretchLab] torch install failed - continuing on CPU" >&2
  fi
  cp "$HERE/requirements.txt" "$VENV/requirements.installed"
fi

# numba's compiled-kernel cache is per machine, so keep it inside the venv
export NUMBA_CACHE_DIR="$VENV/numba_cache"
exec "$PY" -m stretchlab "$@"
