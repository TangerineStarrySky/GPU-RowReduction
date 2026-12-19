"""Fit a three-band policy per operator and validate it on new shapes."""
import argparse
import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import median, quantiles

from .__main__ import environment, save_json
from .plan import (BASELINE_SHAPES, BOUNDARY, CALIBRATION, FIXED, HOLDOUT, OPS,
                   SEGMENT, SMOKE, effective)
from .report import read_records
from .supplement import SHAPES, digest, load_plan

LENGTHS = sorted({n for _, n in CALIBRATION})
EXTRA = list(product((288, 352, 416, 640, 896, 1280), LENGTHS))
TRAIN = CALIBRATION + EXTRA
VALIDATION = list(product((12, 160, 304, 368, 464, 576, 800, 1152, 1536),
                          (128, 384, 768, 1024, 1280, 1536, 2048))) + [
    (12, 32768), (160, 8192), (304, 4096), (576, 4096), (1152, 4096),
    (399, 1023), (831, 1537), (1279, 2049), (11, 24577),
]
ORDERS = ("forward", "reverse", "shuffled")
METHODS = ("naive", "block", "original", "refined")


def check_plan():
    prior = set(BASELINE_SHAPES + HOLDOUT + SHAPES + BOUNDARY + SMOKE)
    if (set(EXTRA) & prior or set(VALIDATION) & (set(TRAIN) | prior)
            or len(set(TRAIN)) != len(TRAIN) or len(set(VALIDATION)) != len(VALIDATION)):
        raise ValueError("Repeated shape or data leakage")


@dataclass(frozen=True)
class Bands:
    cuts: tuple
    warp_max: tuple
    multi_min: tuple

    def choose(self, m, n):
        i = 0 if m <= self.cuts[0] else 1 if m <= self.cuts[1] else 2
        if n <= self.warp_max[i]:
            return "warp"
        start = self.multi_min[i]
        return "multi" if start and n >= start and n > SEGMENT else "block"


def check_timing(row, meta):
    if (row["status"] != "ok" or row["bad"] or row["nonfinite"]
            or not all(math.isfinite(row[k]) for k in ("max_abs", "rel_l2"))
            or (row["op"] == "softmax" and not 0 <= row["row_error"] <= 1e-4)):
        raise ValueError("Failed numerical check")
    for field, stat in [("event_us", "median_us"), ("wall_us", "host_us")]:
        values = row[field]
        if (len(values) != meta["timing"]["rounds"] or median(values) != row[stat]
                or not all(math.isfinite(x) and x > 0 for x in values)):
            raise ValueError("Invalid time samples")
    q1, _, q3 = quantiles(row["event_us"], method="inclusive")
    if q3 - q1 != row["iqr_us"]:
        raise ValueError("Invalid IQR")


def training_data(source, out, meta):
    table = {}
    for path, shapes, stage in [(source / "calibrate.jsonl", CALIBRATION, "calibrate"),
                                (out / "extra.jsonl", EXTRA, "extra")]:
        expected = {(op, m, n, k) for op in OPS for m, n in shapes
                    for k in FIXED if effective(k, n) == k}
        for row in read_records(path):
            key = tuple(row[k] for k in ("op", "m", "n", "method"))
            if (key not in expected or row["stage"] != stage or row["pattern"] != "random"
                    or row["selected"] != row["method"]):
                raise ValueError(f"Unexpected or duplicate training data: {key}")
            check_timing(row, meta)
            expected.remove(key)
            table[key] = row["median_us"], row["iqr_us"]
        if expected:
            raise ValueError("Incomplete calibration")
    return table


def fit_bands(table, op):
    """Minimize the original noise-discounted loss separately for each operator."""
    ms = sorted({m for m, _ in TRAIN})
    costs = {}
    for m, n in TRAIN:
        base, noise = table[op, m, n, "block"]
        for method in ("warp", "multi"):
            t, spread = table[op, m, n, effective(method, n)]
            adjusted = min(base, t + max(noise, spread, .02 * base)) if t < base else t
            costs[m, n, method] = math.log(adjusted / base)

    @lru_cache(None)
    def segment(i, j):
        # The two non-Block branches must not overlap.
        warp = {w: math.fsum(costs[m, n, "warp"] for m in ms[i:j]
                             for n in LENGTHS if n <= w) for w in [0] + LENGTHS}
        multi = {s: math.fsum(costs[m, n, "multi"] for m in ms[i:j]
                              for n in LENGTHS if n >= s) for s in LENGTHS if s > SEGMENT}
        multi[0] = 0.
        return min((warp[w] + multi[s], int(w > 0) + int(s > 0), w, s)
                   for w, s in product(warp, multi) if not s or w < s)

    def score(cuts):
        i, j = cuts
        parts = (segment(0, i), segment(i, j), segment(j, len(ms)))
        return (math.fsum(p[0] for p in parts), sum(p[1] for p in parts),
                -min(i, j-i, len(ms)-j), cuts)

    # At least two distinct calibration row counts support each band.
    valid = [(i, j) for i, j in combinations(range(2, len(ms)-1), 2) if j-i >= 2]
    i, j = min(valid, key=score)
    parts = (segment(0, i), segment(i, j), segment(j, len(ms)))
    return Bands((ms[i-1], ms[j-1]), tuple(p[2] for p in parts), tuple(p[3] for p in parts))


def run_four(case, old, new, timing):
    from .experiment import measure, validate

    calls, rows = {}, []
    for name in METHODS:
        rule = {"original": old, "refined": new}.get(name)
        selected = rule.choose(case.m, case.n) if rule else name
        # Same launch wrapper for both rules. Dispatch occurs inside every timed call.
        call = case.prepare("adaptive" if rule else name, rule)
        case.out.fill_(float("nan"))
        case.work.fill_(float("nan"))
        result = validate(case, call())
        if result["status"] != "ok":
            raise ValueError((name, result))
        calls[name] = call
        rows.append(dict(method=name, selected=selected, **result))
    times = measure(calls, **timing)
    for row in rows:
        row.update(times[row["method"]])
    return rows


def order_cases(order, seed):
    cases = list(product(OPS, VALIDATION))
    if order == "reverse":
        cases.reverse()
    if order == "shuffled":
        Random(seed).shuffle(cases)
    return cases


def collect(path, stage, cases, meta, old, new=None):
    from .experiment import make_case, run_shape

    with path.open("x") as f:
        for op, (m, n) in cases:
            case = make_case(op, m, n, meta["seed"])
            if stage == "extra":
                rows = run_shape(case, FIXED, None, meta["timing"])
            else:
                rows = run_four(case, old[op], new[op], meta["timing"])
            for row in rows:
                row.update(op=op, m=m, n=n, stage=stage, pattern="random")
                check_timing(row, meta)
                f.write(json.dumps(row, allow_nan=False) + "\n")
            del case
            f.flush()
            print(stage, op, m, n, *(f"{r['method']}={r['median_us']:.3f}" for r in rows), flush=True)


def manifest(source, meta):
    return dict(**meta, calibration_sha256=digest(source / "calibrate.jsonl"),
                extra=EXTRA, validation=VALIDATION, orders=ORDERS, methods=METHODS)


def run(source, out):
    import torch
    from .backends import library

    check_plan()
    meta, old = load_plan(source)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        library()
        if environment(torch) != meta["environment"]:
            raise ValueError("Environment differs from the source run")
        out.mkdir(parents=True, exist_ok=False)
        save_json(out / "plan.json", manifest(source, meta))
        collect(out / "extra.jsonl", "extra", product(OPS, EXTRA), meta, old)
        table = training_data(source, out, meta)
        policy = dict(plan_sha256=digest(out / "plan.json"), extra_sha256=digest(out / "extra.jsonl"),
                      rules={op: asdict(fit_bands(table, op)) for op in OPS})
        frozen = out / "policy.json"
        save_json(frozen, policy)
        print("Frozen:", policy, flush=True)
        fingerprint = digest(frozen)
        save_json(out / "test.json", dict(**meta, refined_sha256=fingerprint))
        for order in ORDERS:
            if digest(frozen) != fingerprint:
                raise ValueError("Refined policy changed")
            rules = json.loads(frozen.read_text())["rules"]
            new = {op: Bands(**rules[op]) for op in OPS}
            collect(out / f"{order}.jsonl", order, order_cases(order, meta["seed"]), meta, old, new)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("runs/exp01"))
    p.add_argument("--out", type=Path, default=Path("runs/exp01/refined"))
    args = p.parse_args()
    run(args.source, args.out)
