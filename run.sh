#!/usr/bin/env bash
# =============================================================================
# run.sh: run the tests, the benchmark or any script, with the Python that
# setup.sh installed. Run `bash setup.sh` once first.
#
#     bash run.sh test                         # all tests (the GPU tests too, if a GPU works)
#     bash run.sh benchmark                    # CPU vs GPU timings -> data/benchmark.csv
#     bash run.sh figures [--device gpu]       # every figure in figures/ (options go to every script)
#     bash run.sh <script> [options]           # one script, e.g.  bash run.sh fit_functions --device gpu
#     bash run.sh <script> --help              # options of a script
#     bash run.sh python                       # a Python session with everything installed
#     bash run.sh list                         # list the scripts
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
[ -f .env.sh ] || { echo "Please run 'bash setup.sh' first."; exit 1; }
# shellcheck disable=SC1091
source .env.sh
PY="$CV_PYTHON"

# Filled in as the experiment scripts arrive (steps 3 and 4).
FIGURE_SCRIPTS=()

cmd="${1:-help}"; [ $# -gt 0 ] && shift
case "$cmd" in
    help|-h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' ;;
    list) ls scripts/*.py | xargs -n1 basename | sed 's/\.py$//' | grep -v '^common$' ;;
    test)
        # Run the GPU pass even when the CPU pass fails, and fail if either did.
        status=0
        "$PY" -m pytest "$@" || status=$?
        if [ "${CV_GPU:-0}" = 1 ]; then
            echo; echo "=== the same tests on the GPU"
            "$PY" -m pytest --device gpu "$@" || status=$?
        fi
        exit $status ;;
    python) "$PY" "$@" ;;
    benchmark) "$PY" scripts/benchmark.py "$@" ;;
    figures)
        for s in "${FIGURE_SCRIPTS[@]}"; do
            echo; echo "=== $s"
            "$PY" "scripts/$s.py" "$@"
        done ;;
    *)
        [ -f "scripts/$cmd.py" ] || { echo "No script scripts/$cmd.py. Try: bash run.sh list"; exit 1; }
        "$PY" "scripts/$cmd.py" "$@" ;;
esac
