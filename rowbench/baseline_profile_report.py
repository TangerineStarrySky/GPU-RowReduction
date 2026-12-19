"""Align each library's complete forward trace with the corresponding NCU replays."""
import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from .profile_baseline import CASES, PASSES, SAMPLES, WARMUP
from .report import read_records, write_csv
from .supplement import digest
from .switch_report import METRICS


def verify_metadata(source, out):
    original = json.loads((source / "baseline.json").read_text())
    for tool in ("nsys", "ncu"):
        run = json.loads((out / (tool + ".json")).read_text())
        expected = (PASSES, SAMPLES) if tool == "nsys" else (1, 1)
        if (run["baseline_sha256"] != digest(source / "baseline.jsonl")
                or run["environment"] != original["environment"] or run["seed"] != original["seed"]
                or run["warmup"] != WARMUP or (run["passes"], run["samples"]) != expected
                or [tuple(r["case"]) for r in run["checks"] if r["status"] == "ok"] != CASES):
            raise ValueError(f"Baseline metadata mismatch: {tool}")


def timeline(path):
    query = """
    SELECT v.text,v.start,k.start,k.end,k.gridX*k.gridY*k.gridZ,
           k.blockX*k.blockY*k.blockZ,s.value
    FROM NVTX_EVENTS v
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON v.globalTid=r.globalTid AND r.start BETWEEN v.start AND v.end
    JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=r.correlationId
    JOIN StringIds s ON s.id=k.demangledName
    WHERE v.text!='baseline_suite' ORDER BY v.start,k.start
    """
    labels = {"_".join(map(str, key)): key for key in CASES}
    groups = defaultdict(lambda: defaultdict(list))
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        total = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
        for label, t, start, end, grid, threads, name in db.execute(query):
            groups[labels[label]][t].append((start, end, grid, threads, name))
    expected = 0
    traces = {}
    for key in CASES:
        batches = groups[key]
        if len(batches) != PASSES:
            raise ValueError(f"Missing batches: {key}")
        template, calls = None, []
        for batch in batches.values():
            size, remainder = divmod(len(batch), SAMPLES)
            if remainder or not size or (key[3] != "torch" and size != 1):
                raise ValueError(f"Incomplete multi-kernel trace: {key}, {len(batch)}")
            if any(b[0] < a[1] for a, b in zip(batch, batch[1:])):
                raise ValueError(f"Overlapping kernels: {key}")
            for i in range(0, len(batch), size):
                call = batch[i:i+size]
                signature = [x[2:] for x in call]
                if template is None:
                    template = signature
                if template != signature or any(x[1] <= x[0] for x in call):
                    raise ValueError(f"Inconsistent kernel sequence: {key}")
                calls.append(call)
        traces[key] = calls
        expected += len(template) * PASSES * (SAMPLES + WARMUP)
    if total != expected:
        raise ValueError(f"Unexpected launch count: {total} vs {expected}")
    return traces


def combine(traces, counters, original):
    kernels, cases = [], []
    for key in CASES:
        op, m, n, method = key
        meta = dict(op=op, m=m, n=n, method=method)
        calls = traces[key]
        stages = []
        for idx, (_, _, grid, threads, name) in enumerate(calls[0]):
            c = counters[len(kernels)]
            values = {k: float(c[metric]) for k, metric in METRICS.items()}
            if (int(c["ID"]) != len(kernels) or values["grid"] != grid or values["threads"] != threads
                    or c["Kernel Name"] != name or not all(map(isfinite, values.values()))):
                raise ValueError(f"NCU sequence mismatch at {key}, kernel {idx}")
            if method == "naive" and ("naive_row" not in name or "naive_row" not in c["Kernel Name"]):
                raise ValueError(f"Expected naive CUDA kernel: {name}")
            if method == "triton" and (op not in name or op not in c["Kernel Name"]):
                raise ValueError(f"Expected Triton kernel: {name}")
            durations = [(call[idx][1] - call[idx][0]) / 1000 for call in calls]
            k = dict(**meta, index=idx, ncu_id=len(kernels), name=name, ncu_name=c["Kernel Name"],
                     kernel_us=median(durations), **values)
            k["ld_sectors_per_request"] = k["ld_sectors"] / k["ld_requests"] if k["ld_requests"] else None
            stages.append(k)
            kernels.append(k)
        raw = original[key]
        active = [sum(e - s for s, e, *_ in call) / 1000 for call in calls]
        spans = [(call[-1][1] - call[0][0]) / 1000 for call in calls]
        # Within each NVTX range, include gaps between consecutive forwards.
        batches = [calls[i:i+SAMPLES] for i in range(0, len(calls), SAMPLES)]
        batch_us = [(b[-1][-1][1] - b[0][0][0]) / (1000 * len(b)) for b in batches]
        loads = sum(k["ld_sectors"] for k in stages)
        stores = sum(k["st_sectors"] for k in stages)
        requests = sum(k["ld_requests"] for k in stages)
        cases.append(dict(**meta, event_us=raw["median_us"], iqr_us=raw["iqr_us"], host_us=raw["host_us"],
                          kernels=len(stages), samples=len(calls), batch_us=median(batch_us),
                          active_us=median(active), span_us=median(spans),
                          gap_us=median(s-a for s, a in zip(spans, active)), ld_requests=requests,
                          ld_sectors=loads, st_sectors=stores, ld_sectors_per_request=loads/requests,
                          sectors_bytes_per_element=(loads+stores)*32/(m*n)))
    if len(kernels) != len(counters):
        raise ValueError("Unmatched NCU records")
    return kernels, cases


def report(source, out):
    verify_metadata(source, out)
    traces = timeline(out / "baseline.sqlite")
    original = {(r["op"], r["m"], r["n"], r["method"]): r
                for r in read_records(source / "baseline.jsonl") if r["status"] == "ok"}
    with (out / "counters.csv").open() as f:
        reader = csv.DictReader(f)
        next(reader)  # unit row
        kernels, cases = combine(traces, list(reader), original)
    write_csv(out / "kernels.csv", kernels)
    write_csv(out / "calls.csv", cases)
    print(f"Matched {len(cases)} configurations to {len(kernels)} kernel stages.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("runs/exp01"))
    p.add_argument("--out", type=Path, default=Path("runs/exp01/nsight-baseline"))
    args = p.parse_args()
    report(args.source, args.out)
