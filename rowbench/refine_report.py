"""Offline validation and paired analysis for the three-band policy experiment."""
import argparse
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import geometric_mean, median

from .plan import OPS
from .refine import (METHODS, ORDERS, VALIDATION, check_plan, check_timing,
                     fit_bands, manifest, order_cases, training_data)
from .report import read_records, write_csv
from .supplement import digest, load_plan


def audit_policies(source, out):
    check_plan()
    meta, old = load_plan(source)
    plan = json.loads((out / "plan.json").read_text())
    if plan != json.loads(json.dumps(manifest(source, meta))):
        raise ValueError("Changed plan, metadata or calibration")
    test = json.loads((out / "test.json").read_text())
    if test != dict(**meta, refined_sha256=digest(out / "policy.json")):
        raise ValueError("Policy or test metadata changed")
    table = training_data(source, out, meta)
    new = {op: fit_bands(table, op) for op in OPS}
    expected = dict(plan_sha256=digest(out / "plan.json"), extra_sha256=digest(out / "extra.jsonl"),
                    rules={op: asdict(rule) for op, rule in new.items()})
    if json.loads((out / "policy.json").read_text()) != json.loads(json.dumps(expected)):
        raise ValueError("Frozen policy does not match calibration")
    return meta, old, new


def load_pass(out, order, meta, old, new):
    expected = [(op, m, n, method) for op, (m, n) in order_cases(order, meta["seed"])
                for method in METHODS]
    records = read_records(out / f"{order}.jsonl")
    data = {}
    for key, row in zip(expected, records, strict=True):
        op, m, n, name = key
        rule = {"original": old[op], "refined": new[op]}.get(name)
        actual = tuple(row[k] for k in ("op", "m", "n", "method"))
        if (actual != key or row["stage"] != order or row["pattern"] != "random"
                or row["selected"] != (rule.choose(m, n) if rule else name)):
            raise ValueError(f"Invalid measurement {key}")
        check_timing(row, meta)
        data.setdefault(key[:3], {})[name] = row
    return data


def paired(data):
    cases, passes = [], []
    for op, (m, n) in product(OPS, VALIDATION):
        entries = []
        for order in ORDERS:
            group = data[order][op, m, n]
            old, new = group["original"], group["refined"]
            diff = old["median_us"] - new["median_us"]
            margin = max(old["iqr_us"], new["iqr_us"])
            entry = dict(op=op, m=m, n=n, order=order,
                         previous=old["selected"], current=new["selected"])
            for method, r in group.items():
                entry[method + "_us"] = r["median_us"]
                entry[method + "_iqr_us"] = r["iqr_us"]
                if method != "refined":
                    entry[method + "_ratio"] = r["median_us"] / new["median_us"]
                    entry[method + "_host_ratio"] = r["host_us"] / new["host_us"]
            entry["outside_iqr"] = int(diff > margin) - int(diff < -margin)
            entries.append(entry)
        passes.extend(entries)
        ratios = [e["original_ratio"] for e in entries]
        cases.append(dict(op=op, m=m, n=n, previous=old["selected"], current=new["selected"],
                          changed=old["selected"] != new["selected"],
                          **dict(zip(ORDERS, ratios)),
                          **{k: median(e[k] for e in entries) for k in entries[0] if k.endswith("_ratio")},
                          wins=sum(x > 1 for x in ratios), losses=sum(x < 1 for x in ratios),
                          wins_over_iqr=sum(e["outside_iqr"] == 1 for e in entries),
                          losses_over_iqr=sum(e["outside_iqr"] == -1 for e in entries)))
    return cases, passes


def summaries(cases):
    results = []
    for op in OPS:
        rows = [r for r in cases if r["op"] == op]
        paths = {(r["m"], r["n"]): r["current"] for r in cases if r["op"] != op}
        groups = {
            "all": rows,
            "changed": [r for r in rows if r["changed"]],
            "unchanged": [r for r in rows if not r["changed"]],
            "op_diff": [r for r in rows if r["current"] != paths[r["m"], r["n"]]],
            "uses_warp": [r for r in rows if r["current"] == "warp"],
            "uses_block": [r for r in rows if r["current"] == "block"],
            "uses_multi": [r for r in rows if r["current"] == "multi"],
        }
        for label, group in groups.items():
            if not group:
                continue
            best = max(group, key=lambda r: r["original_ratio"])
            worst = min(group, key=lambda r: r["original_ratio"])
            result = dict(op=op, subset=label, count=len(group))
            for key in group[0]:
                if key.endswith("_ratio") or key in ORDERS:
                    result[key] = geometric_mean(r[key] for r in group)
            for key in ("wins", "losses", "wins_over_iqr", "losses_over_iqr"):
                result["all_passes_" + key] = sum(r[key] == len(ORDERS) for r in group)
            result.update(best_shape=f"{best['m']}x{best['n']}", best=best["original_ratio"],
                          worst_shape=f"{worst['m']}x{worst['n']}", worst=worst["original_ratio"])
            results.append(result)
    return results


def report(source, out):
    meta, old, new = audit_policies(source, out)
    data = {order: load_pass(out, order, meta, old, new) for order in ORDERS}
    cases, passes = paired(data)
    write_csv(out / "triples.csv", passes)
    write_csv(out / "shapes.csv", cases)
    write_csv(out / "summary.csv", summaries(cases))
    print(f"Verified {len(cases)} cases and {len(passes) * len(METHODS)} timed measurements.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("runs/exp01"))
    p.add_argument("--out", type=Path, default=Path("runs/exp01/refined"))
    args = p.parse_args()
    report(args.source, args.out)
