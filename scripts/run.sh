#!/usr/bin/env bash
# Run timings only. Collect Nsight data separately after all timing stages.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 2 )) || [[ $# -eq 2 && $2 != --full ]] || [[ ${1:-} == -* ]]; then
    echo "Usage: bash scripts/run.sh [new-run-directory [--full]]" >&2
    exit 2
fi
out=${1:-runs/$(date +%Y%m%d-%H%M%S)}
if [[ -e "$out" || -L "$out" ]]; then
    echo "Run directory already exists: $out. Choose a new directory." >&2
    exit 1
fi

make test
make
echo "Results: $out"
for stage in smoke check baseline calibrate test report; do
    python3 -m rowbench "$stage" --out "$out"
done
if [[ ${2:-} == --full ]]; then
    python3 -m rowbench.supplement --source "$out" --out "$out/supplement"
    python3 -m rowbench.supplement --report --source "$out" --out "$out/supplement"
    python3 -m rowbench.refine --source "$out" --out "$out/refined"
    python3 -m rowbench.refine_report --source "$out" --out "$out/refined"
fi
