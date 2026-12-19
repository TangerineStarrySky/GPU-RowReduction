"""Probe the Warp/Block boundary using a previously calibrated policy."""
import argparse
import hashlib
import json
import random
from itertools import product
from pathlib import Path

from .__main__ import environment, save_json
from .plan import BASELINE_SHAPES, CALIBRATION, CUDA_TEST, HOLDOUT, OPS
from .policy import Rule, fit
from .report import read_records

MS = (320, 384, 448)
NS = (128, 384, 1024, 1536, 2048)
SHAPES = list(product(MS, NS))
PASSES = ("forward", "reverse", "shuffled")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_plan(source):
    policy = json.loads((source / "policy.json").read_text())
    meta = json.loads((source / "test.json").read_text())
    if (meta["policy_sha256"] != digest(source / "policy.json")
            or policy["calibration_sha256"] != digest(source / "calibrate.jsonl")
            or policy["environment"] != meta["environment"]):
        raise ValueError("Frozen policy, calibration or metadata changed")
    rules = {op: Rule(**policy["rules"][op]) for op in OPS}
    if set(SHAPES).intersection(BASELINE_SHAPES + CALIBRATION + HOLDOUT):
        raise ValueError("Supplement overlaps the original experiment")
    # Different GPUs can yield different thresholds on the same calibration grid.
    if fit(read_records(source / "calibrate.jsonl"))["rules"] != policy["rules"]:
        raise ValueError("The frozen rules do not match this run's calibration")
    return meta, rules


def sequence(order, seed):
    cases = list(product(OPS, SHAPES))
    if order == "reverse":
        cases.reverse()
    elif order == "shuffled":
        random.Random(seed).shuffle(cases)
    return cases


def measure(source, out):
    import torch
    from .backends import library
    from .experiment import make_case, run_shape

    meta, rules = load_plan(source)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        library()
        if environment(torch) != meta["environment"]:
            raise ValueError("Device, CUDA library or software differs from original test")
        out.mkdir(parents=True, exist_ok=False)
        save_json(out / "metadata.json", dict(
            **meta, orders=PASSES, shapes=SHAPES, source=str(source),
            policy=json.loads((source / "policy.json").read_text())["rules"],
        ))
        for order in PASSES:
            with (out / f"{order}.jsonl").open("x") as f:
                for op, (m, n) in sequence(order, meta["seed"]):
                    case = make_case(op, m, n, meta["seed"])
                    rows = run_shape(case, CUDA_TEST, rules[op], meta["timing"])
                    del case
                    for r in rows:
                        r.update(stage="supplement", order=order, op=op, m=m, n=n, pattern="random")
                        f.write(json.dumps(r, allow_nan=False) + "\n")
                    f.flush()
                    if any(r["status"] != "ok" for r in rows):
                        raise ValueError(f"Correctness failed at {order} {op} {m} {n}")
                    print(order, op, m, n, " ".join(
                        f"{r['method']}={r['median_us']:.3f}us" for r in rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/exp01"))
    parser.add_argument("--out", type=Path, default=Path("runs/exp01/supplement"))
    parser.add_argument("--report", action="store_true", help="Rebuild tables from existing measurements")
    args = parser.parse_args()
    if args.report:
        from .supplement_report import report
        report(args.source, args.out)
    else:
        measure(args.source, args.out)


if __name__ == "__main__":
    main()
