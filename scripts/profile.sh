#!/usr/bin/env bash
# Usage: bash scripts/profile.sh runs/main softmax multi 8 32768 [both|nsys|ncu]
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-runs/main}
op=${2:-softmax}
method=${3:-block}
m=${4:-256}
n=${5:-1024}
tool=${6:-both}
case "$tool" in
    both)
        status=0
        for profiler in nsys ncu; do
            bash scripts/profile.sh "$out" "$op" "$method" "$m" "$n" "$profiler" || status=1
        done
        exit "$status" ;;
    nsys|ncu) ;;
    *) echo "Expected both, nsys or ncu" >&2; exit 2 ;;
esac
mkdir -p "$out/profiles"
prefix="$out/profiles/${op}_${method}_${m}x${n}"
cmd=(python3 -m rowbench profile --out "$out" --op "$op" --method "$method" --shape "$m" "$n")

if [[ $tool == nsys ]]; then
    # WSL2 needs CUPTI timestamp conversion. Isolate this setting to nsys.
    if [[ -n ${ROWBENCH_NSYS_HOME:-} ]]; then
        export HOME="$ROWBENCH_NSYS_HOME"
        config="$HOME/.config/NVIDIA Corporation/nsys-config.ini"
        mkdir -p "$(dirname "$config")"
        printf 'CuptiUseRawGpuTimestamps=false\n' > "$config"
    fi
    # PyTorch emits an unregistered NVTX string. Capture just one forward.
    NSYS_NVTX_PROFILER_REGISTER_ONLY=0 nsys profile --sample=none --cpuctxsw=none \
        --trace=cuda,nvtx --capture-range=nvtx --nvtx-capture=rowbench \
        --capture-range-end=stop --output="$prefix" "${cmd[@]}"
    nsys stats --report cuda_api_trace,cuda_gpu_trace --format csv --output "$prefix" "$prefix.nsys-rep"
    trace="${prefix}_cuda_gpu_trace.csv"
    if [[ ! -s $trace ]] || [[ $(wc -l < "$trace") -lt 2 ]]; then
        echo "Missing GPU trace. CUDA API timestamps alone cannot measure kernel duration." >&2
        exit 1
    fi
else
    ncu --nvtx --nvtx-include 'rowbench/' --set full --export "$prefix" "${cmd[@]}"
    ncu --import "$prefix.ncu-rep" --page raw --csv > "$prefix.csv"
    if [[ $(wc -l < "$prefix.csv") -lt 3 ]]; then
        echo "Missing Nsight Compute metrics." >&2
        exit 1
    fi
fi
