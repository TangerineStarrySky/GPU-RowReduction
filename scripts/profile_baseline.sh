#!/usr/bin/env bash
# Never run concurrently with the timing stages.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 1 ]]; then
    echo "Usage: bash $0 RUN_DIRECTORY" >&2
    exit 2
fi
src=$1
out="$src/nsight-baseline"
for file in baseline.json baseline.jsonl; do
    if [[ ! -s "$src/$file" ]]; then
        echo "Missing $src/$file. Run the timing stages first." >&2
        exit 1
    fi
done
for tool in nvidia-smi nsys ncu; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
mkdir "$out"
nvidia-smi > "$out/gpu-before.txt"
nsys --version > "$out/versions.txt"
ncu --version >> "$out/versions.txt"
(
    if [[ -n ${ROWBENCH_NSYS_HOME:-} ]]; then
        export HOME="$ROWBENCH_NSYS_HOME"
        config="$HOME/.config/NVIDIA Corporation/nsys-config.ini"
        mkdir -p "$(dirname "$config")"
        printf 'CuptiUseRawGpuTimestamps=false\n' > "$config"
    fi
    NSYS_NVTX_PROFILER_REGISTER_ONLY=0 nsys profile --sample=none --cpuctxsw=none \
        --trace=cuda,nvtx --capture-range=nvtx --nvtx-capture=baseline_suite \
        --capture-range-end=stop --export=sqlite --output="$out/baseline" \
        python3 -m rowbench.profile_baseline nsys "$src" "$out"
) > "$out/nsys.log" 2>&1
metrics=(
    launch__grid_size launch__block_size launch__registers_per_thread
    launch__waves_per_multiprocessor gpu__time_duration.sum
    smsp__inst_executed.sum sm__warps_active.avg.pct_of_peak_sustained_active
    smsp__warps_eligible.avg.per_cycle_active smsp__issue_active.avg.pct_of_peak_sustained_active
    smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio
    smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
    smsp__average_warps_issue_stalled_wait_per_issue_active.ratio
    sm__throughput.avg.pct_of_peak_sustained_elapsed
    gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed
    l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
    l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
    l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum
)
ncu --nvtx --nvtx-include 'rowbench/' --clock-control none --cache-control none \
    --metrics "$(IFS=,; echo "${metrics[*]}")" --export "$out/baseline" \
    python3 -m rowbench.profile_baseline ncu "$src" "$out" > "$out/ncu.log" 2>&1
ncu --import "$out/baseline.ncu-rep" --page raw --csv --print-units base > "$out/counters.csv"
wc -l "$out/counters.csv"
nvidia-smi > "$out/gpu-after.txt"
python3 -m rowbench.baseline_profile_report --source "$src" --out "$out"
