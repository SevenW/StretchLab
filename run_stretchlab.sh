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
  # pick the newest Python >= 3.10. Also look in the Homebrew and python.org
  # locations: they are missing from PATH when started via ssh, Finder or an IDE,
  # and Apple's /usr/bin/python3 (3.9) is too old.
  BASE=""
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    for p in "$(command -v "$c" 2>/dev/null || true)" "/opt/homebrew/bin/$c" "/usr/local/bin/$c" \
             "/Library/Frameworks/Python.framework/Versions/Current/bin/$c"; do
      if [ -n "$p" ] && [ -x "$p" ] &&
         "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
        BASE="$p"; break 2
      fi
    done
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
  cp "$HERE/requirements.txt" "$VENV/requirements.installed"
fi

# numba's compiled-kernel cache is per machine, so keep it inside the venv
export NUMBA_CACHE_DIR="$VENV/numba_cache"
exec "$PY" -m stretchlab "$@"
