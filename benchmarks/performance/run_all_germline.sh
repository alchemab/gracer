#!/usr/bin/env bash
# Run each germline benchmark in its own clean Python process, then plot.
#
# Usage (from repo root):
#   conda run -n better_anarci bash benchmarks/performance/run_all_germline.sh
#   conda run -n better_anarci bash benchmarks/performance/run_all_germline.sh --counts 1000 --repeats 2

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$SCRIPT_DIR/tools"

EXTRA_ARGS=("$@")

echo "=== GRACER germline ==="
python "$TOOLS_DIR/bench_gracer_germline.py" "${EXTRA_ARGS[@]}"

echo ""
echo "=== ANARCI germline ==="
python "$TOOLS_DIR/bench_anarci_germline.py" "${EXTRA_ARGS[@]}"

echo ""
echo "=== antpack germline ==="
python "$TOOLS_DIR/bench_antpack_germline.py" "${EXTRA_ARGS[@]}"

echo ""
echo "=== Plotting ==="
DATASET="oas_heavy"
for i in "${!EXTRA_ARGS[@]}"; do
    if [[ "${EXTRA_ARGS[$i]}" == "--dataset" ]]; then
        DATASET="${EXTRA_ARGS[$((i+1))]}"
    fi
done

NCPU_ARG=""
for i in "${!EXTRA_ARGS[@]}"; do
    if [[ "${EXTRA_ARGS[$i]}" == "--ncpu" ]]; then
        NCPU_ARG="--ncpu ${EXTRA_ARGS[$((i+1))]}"
    fi
done

python "$SCRIPT_DIR/plot.py" --dataset "$DATASET" --germline $NCPU_ARG
