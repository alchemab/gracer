#!/usr/bin/env bash
# Run each tool benchmark in its own clean Python process, then plot.
#
# Usage (from repo root):
#   conda run -n better_anarci bash benchmarks/performance/run_all.sh
#   conda run -n better_anarci bash benchmarks/performance/run_all.sh --counts 1000 --repeats 2
#
# Extra args are forwarded to each per-tool script (counts, repeats, dataset, ncpu).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$SCRIPT_DIR/tools"

# Forward any extra args passed to this script
EXTRA_ARGS=("$@")

echo "=== GRACER ==="
python "$TOOLS_DIR/bench_gracer.py" "${EXTRA_ARGS[@]}"

echo ""
echo "=== ANARCI ==="
python "$TOOLS_DIR/bench_anarci.py" "${EXTRA_ARGS[@]}"

echo ""
echo "=== antpack ==="
python "$TOOLS_DIR/bench_antpack.py" "${EXTRA_ARGS[@]}"

echo ""
echo "=== immunum ==="
python "$TOOLS_DIR/bench_immunum.py" "${EXTRA_ARGS[@]}"

# ANARCI-II is opt-in (very slow on CPU)
if [[ " ${EXTRA_ARGS[*]} " =~ " --anarcii " ]]; then
    echo ""
    echo "=== ANARCI-II ==="
    python "$TOOLS_DIR/bench_anarcii.py" "${EXTRA_ARGS[@]//--anarcii/}"
fi

echo ""
echo "=== Plotting ==="
# Extract --dataset if passed, default to oas_heavy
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

python "$SCRIPT_DIR/plot.py" --dataset "$DATASET" $NCPU_ARG
