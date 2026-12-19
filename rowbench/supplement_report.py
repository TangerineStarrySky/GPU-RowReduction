"""Validate and summarize the three passes of the frozen-policy supplement."""
import json
from math import isfinite
from statistics import geometric_mean, median, quantiles

from .plan import CUDA_TEST, OPS, effective
from .report import read_records, write_csv
from .supplement import NS, PASSES, SHAPES, load_plan, sequence


def validate_pass(rows, order, meta, rules):
    expected = [(op, m, n, k) for op, (m, n) in sequence(order, meta["seed"])
                for k in CUDA_TEST if effective(k, n) == k]
    if len(rows) != len(expected):
        raise ValueError(f"Incomplete pass: {order}")
    groups = {}
    for r, key in zip(rows, expected):
        op, m, n, method = key
        chosen = rules[op].choose(m, n) if method == "adaptive" else method
        if (r["stage"] != "supplement" or r["order"] != order or r["pattern"] != "random"
                or (r["op"], r["m"], r["n"], r["method"]) != key or r["selected"] != chosen
                or r["status"] != "ok" or r["bad"] or r["nonfinite"]
                or (op == "softmax" and r["row_error"] > 1e-4)):
            raise ValueError(f"Unexpected or failed record: {order} {key}")
        for clock, field in (("event_us", "median_us"), ("wall_us", "host_us")):
            t = r[clock]
            if (len(t) != meta["timing"]["rounds"] or not all(isfinite(x) and x > 0 for x in t)
                    or median(t) != r[field]):
                raise ValueError(f"Invalid timing: {order} {key} {clock}")
        q1, _, q3 = quantiles(r["event_us"], method="inclusive")
        if q3 - q1 != r["iqr_us"]:
            raise ValueError(f"Incorrect IQR: {order} {key}")
        groups.setdefault((op, m, n), {})[method] = r
    return groups


def summarize(passes):
    cases, details = [], []
    for op in OPS:
        for m, n in SHAPES:
            results = []
            for order in PASSES:
                g = passes[order][op, m, n]
                b, a = g["block"], g["adaptive"]
                delta = b["median_us"] - a["median_us"]
                margin = max(b["iqr_us"], a["iqr_us"])
                results.append(dict(
                    op=op, m=m, n=n, order=order, selected=a["selected"],
                    **{k + "_us": v["median_us"] for k, v in g.items()},
                    **{k + "_iqr_us": v["iqr_us"] for k, v in g.items()},
                    block_over_adaptive=b["median_us"] / a["median_us"],
                    block_over_warp=b["median_us"] / g["warp"]["median_us"],
                    host_block_over_adaptive=b["host_us"] / a["host_us"],
                    above_iqr=delta > margin, below_iqr=delta < -margin,
                ))
            details.extend(results)
            ratios = [r["block_over_adaptive"] for r in results]
            cases.append(dict(
                op=op, m=m, n=n, selected=results[0]["selected"],
                **dict(zip(PASSES, ratios)), speedup=median(ratios),
                warp_speedup=median(r["block_over_warp"] for r in results),
                host_speedup=median(r["host_block_over_adaptive"] for r in results),
                faster=sum(v > 1 for v in ratios),
                above_iqr=sum(r["above_iqr"] for r in results),
                below_iqr=sum(r["below_iqr"] for r in results),
            ))
    return cases, details


def plot(out, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 6.6), sharex=True, sharey=True, layout="constrained")
    shapes = sorted(SHAPES, key=lambda s: (s[1], s[0]))
    for ax, op in zip(axes, OPS):
        index = {(r["m"], r["n"]): r for r in cases if r["op"] == op}
        ax.axvline(1, color="#34495e", linestyle="--", linewidth=1)
        for i, s in enumerate(shapes):
            row = index[s]
            values = [row[k] for k in PASSES]
            color = "#007980" if row["selected"] == "warp" else "#b75522"
            if i % 3 == 0:
                ax.axhspan(i - .5, i + 2.5, color="#f0f3f6" if i % 6 == 0 else "white", zorder=-1)
            ax.plot([min(values), max(values)], [i, i], color=color, alpha=.65)
            ax.scatter(values, [i]*3, color=color, s=18, facecolors="white", zorder=3)
            ax.scatter(row["speedup"], i, s=32, color=color, zorder=4)
        ax.set(yticks=range(len(shapes)), yticklabels=[f"{m} × {n}" for m, n in shapes],
               ylim=(len(shapes)-.5, -.5), title="Softmax" if op == "softmax" else "RMSNorm",
               xlabel="Block time / Adaptive time (×)")
    fig.suptitle("Adaptive vs Block    |    Median and range of three passes", fontsize=14)
    fig.text(.5, -.035, "Teal: Warp selected     ·     Orange: Block selected     ·     Above 1: Adaptive faster",
             ha="center")
    fig.savefig(out / "switch.pdf", bbox_inches="tight")
    plt.close(fig)


def report(source, out):
    meta, rules = load_plan(source)
    saved = json.loads((out / "metadata.json").read_text())
    if (any(saved[k] != v for k, v in meta.items()) or saved["shapes"] != list(map(list, SHAPES))
            or saved["orders"] != list(PASSES)
            or saved["policy"] != json.loads((source / "policy.json").read_text())["rules"]):
        raise ValueError("Original test metadata or shape plan changed")
    passes = {order: validate_pass(read_records(out / f"{order}.jsonl"), order, meta, rules)
              for order in PASSES}
    cases, details = summarize(passes)
    summary = []
    for op in OPS:
        for branch in ("warp", "block"):
            rows = [r for r in cases if r["op"] == op and r["selected"] == branch]
            if not rows:
                continue
            summary.append(dict(
                op=op, selected=branch, count=len(rows),
                **{key: geometric_mean(r[key] for r in rows)
                   for key in ("speedup", "warp_speedup", "host_speedup", *PASSES)},
                consistently_faster=sum(r["faster"] == len(PASSES) for r in rows),
                consistently_above_iqr=sum(r["above_iqr"] == len(PASSES) for r in rows),
                consistently_below_iqr=sum(r["below_iqr"] == len(PASSES) for r in rows),
            ))
    widths = []
    for op in OPS:
        for n in NS:
            group = [r for r in cases if r["op"] == op and r["n"] == n]
            selected = {r["selected"] for r in group}
            branch = selected.pop() if len(selected) == 1 else "mixed"
            widths.append(dict(op=op, n=n, selected=branch, count=len(group),
                               speedup=geometric_mean(r["speedup"] for r in group),
                               warp_speedup=geometric_mean(r["warp_speedup"] for r in group),
                               faster=sum(r["speedup"] > 1 for r in group)))
    write_csv(out / "widths.csv", widths)
    write_csv(out / "measurements.csv", details)
    write_csv(out / "shapes.csv", cases)
    write_csv(out / "summary.csv", summary)
    plot(out, cases)
