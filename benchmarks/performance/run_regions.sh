#!/usr/bin/env bash
# Benchmark end-to-end region annotation (CDR/FWR) across all tools and plot.
#
# Usage (from repo root):
#   conda run -n better_anarci bash benchmarks/performance/run_regions.sh
#   conda run -n better_anarci bash benchmarks/performance/run_regions.sh --counts 1000 --repeats 2
#   conda run -n better_anarci bash benchmarks/performance/run_regions.sh --anarcii
#
# Extra args are forwarded to bench_regions.py (counts, repeats, dataset, ncpu, anarcii).

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$SCRIPT_DIR/tools"

EXTRA_ARGS=("$@")

echo "=== Region annotation benchmark ==="
python "$TOOLS_DIR/bench_regions.py" "${EXTRA_ARGS[@]}"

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

python "$SCRIPT_DIR/plot_regions.py" --dataset "$DATASET" $NCPU_ARG
