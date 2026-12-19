"""Join profiler output to existing Warp/Block measurements. Runs without a GPU."""
import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

from .plan import OPS
from .profile_switch import CASES, PASSES, POINTS, SAMPLES, WARMUP
from .report import read_records, write_csv
from .supplement import MS, NS, load_plan

METRICS = {
    "grid": "launch__grid_size",
    "threads": "launch__block_size",
    "registers": "launch__registers_per_thread",
    "waves": "launch__waves_per_multiprocessor",
    "instructions": "smsp__inst_executed.sum",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible": "smsp__warps_eligible.avg.per_cycle_active",
    "issue_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "barrier": "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "long_scoreboard": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "wait": "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "ld_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "ld_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "st_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
}


def verify_launch(key, grid, threads, name):
    op, m, _, method = key
    signature = f"single_row<(bool){int(op == 'softmax')}, (bool){int(method == 'warp')}>"
    blocks = (m + 7) // 8 if method == "warp" else m
    if signature not in name or grid != blocks or threads != 256:
        raise ValueError(f"Unexpected CUDA launch for {key}: {name}, {grid}, {threads}")


def counters(path):
    with path.open() as f:
        reader = csv.DictReader(f)
        next(reader)  # units
        rows = list(reader)
    result = {}
    for index, (key, row) in enumerate(zip(CASES, rows, strict=True)):
        fields = {k: float(row[metric]) for k, metric in METRICS.items()}
        if int(row["ID"]) != index or not all(map(isfinite, fields.values())):
            raise ValueError(f"Missing or unordered counters for {key}")
        verify_launch(key, fields["grid"], fields["threads"], row["Kernel Name"])
        fields["instructions_per_row"] = fields["instructions"] / key[1]
        fields["ld_sectors_per_request"] = fields["ld_sectors"] / fields["ld_requests"]
        result[key] = fields
    return result


def timeline(path):
    # Match host launches to NVTX by thread, then to GPU kernels by correlation ID.
    # A GPU kernel may start outside its CPU launch range.
    query = """
    SELECT v.text,v.start,k.start,k.end,k.gridX,k.blockX,s.value
    FROM NVTX_EVENTS v
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.globalTid=v.globalTid AND r.start BETWEEN v.start AND v.end
    JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=r.correlationId
    JOIN StringIds s ON s.id=k.demangledName
    WHERE v.text!='rowbench_suite' ORDER BY v.start,k.start
    """
    names = {"_".join(map(str, key)): key for key in CASES}
    groups = defaultdict(lambda: defaultdict(list))
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for label, t, start, end, grid, block, name in db.execute(query):
            key = names[label]
            verify_launch(key, grid, block, name)
            groups[key][t].append((start, end))
    result, raw = {}, []
    for key in CASES:
        batches = groups[key]
        if len(batches) != PASSES:
            raise ValueError(f"Incomplete NVTX ranges for {key}")
        stats = []
        for i, batch in enumerate(batches.values(), 1):
            durations = [(end - start) / 1000 for start, end in batch]
            gaps = [(b[0] - a[1]) / 1000 for a, b in zip(batch, batch[1:])]
            if len(batch) != SAMPLES or min(durations) <= 0 or min(gaps) < 0:
                raise ValueError(f"Invalid GPU timeline for {key}")
            stats.append(dict(kernel_us=median(durations), gap_us=median(gaps),
                              span_per_call_us=(batch[-1][1] - batch[0][0]) / (1000 * SAMPLES)))
            raw.append(dict(op=key[0], m=key[1], n=key[2], method=key[3], batch=i, **stats[-1]))
        result[key] = {k: median(row[k] for row in stats) for k in stats[0]}
    return result, raw


def event_ratios(source):
    ratios = {}
    with (source / "supplement/shapes.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["op"], int(row["m"]), int(row["n"])
            ratios[key] = "supplement", float(row["warp_speedup"])
    for stage in ("test", "calibrate"):
        times = {(r["op"], r["m"], r["n"], r["method"]): r["median_us"]
                 for r in read_records(source / (stage + ".jsonl"))}
        for op, m, n, method in times:
            if method == "warp":
                ratios[op, m, n] = stage, times[op, m, n, "block"] / times[op, m, n, "warp"]
    return ratios


def summarize(source, out):
    meta, _ = load_plan(source)
    for tool in ("ncu", "nsys"):
        run = json.loads((out / f"{tool}.json").read_text())
        if any(run[k] != meta[k] for k in ("environment", "seed", "policy_sha256")):
            raise ValueError(f"Experiment mismatch: {tool}")
        expected = (PASSES, SAMPLES) if tool == "nsys" else (1, 1)
        if (run["warmup"] != WARMUP or (run["passes"], run["samples"]) != expected
                or [tuple(r["case"]) for r in run["checks"] if r["status"] == "ok"] != CASES):
            raise ValueError(f"Invalid measurements: {tool}")
    traces, batches = timeline(out / "switch.sqlite")
    hardware = counters(out / "counters.csv")
    ratios = event_ratios(source)
    kernels = {key: dict(op=key[0], m=key[1], n=key[2], method=key[3],
                         **traces[key], **hardware[key]) for key in CASES}
    pairs = []
    for op in OPS:
        for m, n in POINTS:
            a, b = (kernels[op, m, n, k] for k in ("warp", "block"))
            stage, ratio = ratios[op, m, n]
            pairs.append(dict(op=op, m=m, n=n, stage=stage, event_block_over_warp=ratio,
                              kernel_block_over_warp=b["kernel_us"] / a["kernel_us"],
                              span_block_over_warp=b["span_per_call_us"] / a["span_per_call_us"],
                              warp_us=a["kernel_us"], block_us=b["kernel_us"],
                              **{f"{k}_{field}": row[field] for k, row in (("warp", a), ("block", b))
                                 for field in ("instructions_per_row", "occupancy_pct", "eligible",
                                               "barrier", "long_scoreboard", "gap_us")}))
    widths = []
    for op in OPS:
        for n in NS:
            rows = [r for r in pairs if r["op"] == op and r["m"] in MS and r["n"] == n]
            widths.append(dict(op=op, n=n, **{k: geometric_mean(r[k] for r in rows) for k in
                               ("event_block_over_warp", "kernel_block_over_warp", "span_block_over_warp")}))
    write_csv(out / "batches.csv", batches)
    write_csv(out / "kernels.csv", list(kernels.values()))
    write_csv(out / "pairs.csv", pairs)
    write_csv(out / "widths.csv", widths)
    return widths, pairs


def plot(out, widths):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
    font = next((name for name in fonts if name in installed), None)
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    x = range(len(NS))
    for ax, op in zip(axes, OPS):
        group = [r for r in widths if r["op"] == op]
        ax.axhline(1, linestyle="--", color="#404a5c", linewidth=1)
        for field, label, marker, color in [
            ("kernel_block_over_warp", "Nsight Systems · 单内核" if font else "Nsight Systems · Kernel",
             "o", "#11756f"),
            ("event_block_over_warp", "CUDA Event · 连续调用" if font else "CUDA Event · Batch",
             "s", "#b5471e")
        ]:
            values = [r[field] for r in group]
            ax.plot(x, values, marker=marker, lw=2, color=color, label=label)
            for i, value in enumerate(values):
                kernel_higher = group[i]["kernel_block_over_warp"] >= group[i]["event_block_over_warp"]
                offset = 10 if (marker == "o") == kernel_higher else -16
                ax.annotate(f"{value:.2f}", (i, value), xytext=(0, offset),
                            textcoords="offset points", ha="center", color=color, fontsize=9,
                            bbox=dict(facecolor="white", edgecolor="none", pad=.35, alpha=.93))
        ax.set(xticks=list(x), xticklabels=NS, xlim=(-.32, 4.32), ylim=(.19, 2.80),
               title=("Softmax" if op == "softmax" else "RMSNorm") + "   ·   M = 320, 384, 448",
               xlabel="行长 N" if font else "Columns N")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Block 耗时 / Warp 耗时" if font else "Block time / Warp time")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.subplots_adjust(top=.78, bottom=.18, wspace=.12, left=.08, right=.98)
    fig.savefig(out / "crossover.pdf")
    fig.savefig(out / "crossover.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("runs/exp01"))
    p.add_argument("--out", type=Path, default=Path("runs/exp01/nsight-switch"))
    args = p.parse_args()
    widths, pairs = summarize(args.source, args.out)
    plot(args.out, widths)
    print(f"Verified {len(pairs)} strategy pairs and {len(CASES)*PASSES*SAMPLES} traced kernels.")


if __name__ == "__main__":
    main()
