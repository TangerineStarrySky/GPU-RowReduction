"""Offline reporting. Never use holdout timings to change a rule."""
import csv
import hashlib
import json
from statistics import geometric_mean

from .plan import (
    BASELINE, BASELINE_SHAPES, CALIBRATION, CONTROLS, CUDA_TEST, FIXED,
    HOLDOUT, IRREGULAR_HOLDOUT, OPS, SEGMENT, effective,
)
from .policy import Rule, calibration_data


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def baseline_rows(records):
    measured = {}
    for rec in records:
        key = rec["op"], rec["m"], rec["n"]
        name = rec["method"]
        if rec["stage"] != "baseline" or key[1:] not in BASELINE_SHAPES or key[0] not in OPS:
            raise ValueError("unexpected baseline shape")
        group = measured.setdefault(key, {})
        if name not in BASELINE or name in group:
            raise ValueError("duplicate or unknown baseline method")
        if rec["status"] == "unsupported" and name == "triton":
            group[name] = None
        elif rec["status"] == "ok":
            group[name] = rec["median_us"]
        else:
            raise ValueError(f"failed baseline validation: {key} {name}")
    rows = []
    for op in OPS:
        for m, n in BASELINE_SHAPES:
            group = measured.get((op, m, n), {})
            if set(group) != set(BASELINE):
                raise ValueError(f"incomplete baseline: {op} {m} {n}")
            rows.append(dict(op=op, m=m, n=n, **{k + "_us": group[k] for k in BASELINE}))
    return rows


def compare(records, policy):
    measured = {}
    for rec in records:
        key = rec["op"], rec["m"], rec["n"]
        name = rec["method"]
        if rec["stage"] != "test" or key[1:] not in HOLDOUT or rec["op"] not in OPS:
            raise ValueError("unexpected holdout shape")
        by_name = measured.setdefault(key, {})
        if name in by_name or name not in CUDA_TEST:
            raise ValueError("duplicate or unknown method")
        if rec["status"] != "ok":
            raise ValueError(f"failed validation: {key} {name}")
        by_name[name] = rec

    details, summaries = [], []
    for op in OPS:
        rule = Rule(**policy["rules"][op])
        fixed = policy["best_fixed"][op]
        rows = []
        for m, n in HOLDOUT:
            group = measured.get((op, m, n), {})
            if n <= SEGMENT and "block" in group:
                group["multi"] = group["block"]
            if set(group) != set(CUDA_TEST):
                raise ValueError(f"incomplete holdout: {op} {m} {n}")
            chosen = group["adaptive"]["selected"]
            if chosen != rule.choose(m, n):
                raise ValueError("selected path disagrees with frozen policy")
            times = {k: v.get("median_us") for k, v in group.items()}
            fastest = min(FIXED, key=times.get)
            adaptive = times["adaptive"]
            host = group["adaptive"]["host_us"]
            rows.append(dict(
                op=op, subset="irregular" if (m, n) in IRREGULAR_HOLDOUT else "regular",
                m=m, n=n, selected=chosen, best_fixed=fixed, fastest=fastest,
                **{k + "_us": times[k] for k in CUDA_TEST},
                **{k + "_iqr_us": group[k]["iqr_us"] for k in CUDA_TEST},
                naive_speedup=times["naive"] / adaptive,
                host_naive_speedup=group["naive"]["host_us"] / host,
                block_speedup=times["block"] / adaptive,
                fixed_speedup=times[fixed] / adaptive,
                oracle_gap_pct=100 * (adaptive / times[fastest] - 1),
                host_fixed_speedup=group[fixed]["host_us"] / host,
                dispatch_delta_us=host - group[chosen]["host_us"],
            ))
        for subset in ("regular", "irregular"):
            part = [r for r in rows if r["subset"] == subset]
            stats = dict(op=op, subset=subset, count=len(part), best_fixed=fixed)
            for name in ("naive", "block", "fixed"):
                field = name + "_speedup"
                worst = min(part, key=lambda row: row[field])
                stats["geomean_vs_" + name] = geometric_mean(r[field] for r in part)
                stats["worst_vs_" + name] = worst[field]
                stats["worst_shape_vs_" + name] = f"{worst['m']}x{worst['n']}"
            for name in ("naive", "fixed"):
                stats["geomean_host_vs_" + name] = geometric_mean(
                    r["host_" + name + "_speedup"] for r in part)
            summaries.append(stats)
        details.extend(rows)
    return details, summaries


def paired_rows(details):
    def path(row, name):
        return row["selected"] if name == "adaptive" else effective(name, row["n"])

    index = {(r["op"], r["m"], r["n"]): r for r in details}
    rows = []
    for op in OPS:
        for (m, n), (cm, cn) in CONTROLS.items():
            case, control = index[op, m, n], index[op, cm, cn]
            for name in CUDA_TEST:
                t, ref = case[name + "_us"], control[name + "_us"]
                spread, ref_spread = case[name + "_iqr_us"], control[name + "_iqr_us"]
                rows.append(dict(
                    op=op, m=m, n=n, control_m=cm, control_n=cn, method=name,
                    path=path(case, name), control_path=path(control, name),
                    median_us=t, iqr_us=spread, control_median_us=ref, control_iqr_us=ref_spread,
                    delta_us=t - ref, within_iqr=abs(t - ref) <= max(spread, ref_spread),
                ))
    return rows


def plot_calibration(directory, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    ms = sorted({m for m, _ in CALIBRATION})
    ns = sorted({n for _, n in CALIBRATION})
    labels = ["Warp", "Block", "Multi", "Tie"]
    palette = ListedColormap(["#97cbd8", "#e7d59e", "#c2b0de", "#eeeeee"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), layout="constrained")
    for ax, op in zip(axes, OPS):
        grid = []
        for i, m in enumerate(ms):
            line = []
            for j, n in enumerate(ns):
                values = data[op, m, n]
                unique = dict.fromkeys(effective(name, n) for name in FIXED)
                a, b = sorted(unique, key=lambda k: values[k][0])[:2]
                time, spread = values[a]
                tie = values[b][0] - time <= max(spread, values[b][1], .02 * time)
                index = 3 if tie else FIXED.index(a)
                line.append(index)
                ax.text(j, i, labels[index], ha="center", va="center")
            grid.append(line)
        ax.imshow(grid, aspect="auto", cmap=palette, vmin=0, vmax=3)
        ax.set(xticks=range(len(ns)), xticklabels=ns, yticks=range(len(ms)), yticklabels=ms,
               xlabel="Columns N", ylabel="Rows M", title=op)
    fig.savefig(directory / "calibration.pdf")
    plt.close(fig)


def plot_curves(path, rows, series, speedup=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_counts = sorted({r["m"] for r in rows})
    fig, axes = plt.subplots(len(row_counts), len(OPS), figsize=(10, 2.65 * len(row_counts)),
                             layout="constrained", squeeze=False)
    for col, op in enumerate(OPS):
        for ax, m in zip(axes[:, col], row_counts):
            points = [r for r in rows if r["op"] == op and r["m"] == m]
            for field, label in series:
                ax.plot([r["n"] for r in points], [r[field] for r in points],
                        marker="o", label=label)
            if speedup:
                ax.axhline(1, color="0.35", linestyle="--", linewidth=1)
            ax.set(xscale="log", yscale="log", xlabel="Columns N",
                   ylabel="Adaptive speedup (x)" if speedup else "Median latency (us)",
                   title=f"{op}   M = {m}")
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_irregular(directory, details):
    """Separate points for irregular shapes, without implying a continuous sweep."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(OPS), figsize=(10, 5), sharey=True, layout="constrained")
    labels = [f"{m} × {n}" for m, n in IRREGULAR_HOLDOUT]
    for ax, op in zip(axes, OPS):
        points = [r for r in details if r["op"] == op and r["subset"] == "irregular"]
        for key, offset, color, marker, label in (
            ("block_speedup", -.13, "#007980", "o", "vs Block"),
            ("fixed_speedup", .13, "#b75522", "s", "vs best fixed"),
        ):
            ax.scatter([r[key] for r in points], [i + offset for i in range(len(points))],
                       color=color, marker=marker, label=label)
        ax.axvline(1, color="0.35", linestyle="--", linewidth=1)
        ax.set(yticks=range(len(labels)), yticklabels=labels, title=op,
               xlabel="Adaptive speedup (×)", ylim=(len(labels) - .5, -.5))
        ax.grid(alpha=.2)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, fontsize=9)
    fig.savefig(directory / "irregular.pdf")
    plt.close(fig)


def report(directory):
    # Each part can be inspected independently, including before calibration.
    baseline = directory / "baseline.jsonl"
    if baseline.exists():
        rows = baseline_rows(read_records(baseline))
        write_csv(directory / "baseline.csv", rows)
        plot_curves(directory / "baseline.pdf", rows, [
            ("naive_us", "CUDA naive"), ("triton_us", "Triton"), ("torch_us", "PyTorch"),
        ])
        print(f"Baseline: {len(rows)} rows in {directory / 'baseline.csv'}")
    if not (directory / "test.jsonl").exists():
        if baseline.exists():
            return
        raise ValueError("run baseline or calibrate + test before report")

    raw = (directory / "policy.json").read_bytes()
    if json.loads((directory / "test.json").read_text())["policy_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("policy changed after holdout")
    policy = json.loads(raw)
    path = directory / "calibrate.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != policy["calibration_sha256"]:
        raise ValueError("calibration file changed")
    data = calibration_data(read_records(path))
    details, summary = compare(read_records(directory / "test.jsonl"), policy)
    write_csv(directory / "holdout.csv", details)
    write_csv(directory / "pairs.csv", paired_rows(details))
    write_csv(directory / "summary.csv", summary)
    plot_calibration(directory, data)
    plot_irregular(directory, details)
    regular = [r for r in details if r["subset"] == "regular"]
    plot_curves(directory / "cuda_speedup.pdf", regular, [
        ("naive_speedup", "vs Naive"), ("block_speedup", "vs Block"),
        ("fixed_speedup", "vs best fixed"),
    ], speedup=True)
    print(json.dumps(summary, indent=2))
