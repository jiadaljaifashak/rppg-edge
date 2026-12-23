#!/usr/bin/env bash
# data/derived -> every table, figure and README number. No videos or hardware needed.
#   ./reproduce.sh            (set PYTHON=... to choose the interpreter)
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${PYTHON:-}" ]; then
  for p in .venv/bin/python .venv/Scripts/python.exe python3 python; do
    if command -v "$p" >/dev/null 2>&1; then PYTHON=$p; break; fi
  done
fi
"$PYTHON" -m eval.run_eval
"$PYTHON" -m eval.plots
"$PYTHON" -m eval.report
