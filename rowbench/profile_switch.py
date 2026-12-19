"""Run the frozen exp01 Warp/Block comparison under one profiler at a time."""
import argparse
from contextlib import nullcontext
from pathlib import Path

from .__main__ import environment, save_json
from .plan import OPS
from .supplement import SHAPES, load_plan

# Supplement, then main holdout, then two larger calibration references.
POINTS = SHAPES + [(1024, n) for n in (128, 384, 1024, 2048)] + [(4096, 1536), (4096, 3072)]
CASES = [(op, m, n, k) for op in OPS for m, n in POINTS for k in ("warp", "block")]
WARMUP = 10
SAMPLES = 30
PASSES = 3


def main():
    import torch
    from .experiment import make_case, validate

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tool", choices=["nsys", "ncu"])
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    meta, _ = load_plan(args.source)
    timeline = args.tool == "nsys"
    nvtx = torch.cuda.nvtx.range
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        if environment(torch) != meta["environment"]:
            raise ValueError("Device, library or software changed since original run")
        # Bind both candidates to the same input and preallocate before capture.
        launchers, checks = {}, []
        for op in OPS:
            for m, n in POINTS:
                case = make_case(op, m, n, meta["seed"])
                for method in ("warp", "block"):
                    key = (op, m, n, method)
                    fn = case.prepare(method)
                    case.out.fill_(float("nan"))
                    check = validate(case, fn())
                    if check["status"] != "ok":
                        raise ValueError((key, check))
                    checks.append(dict(case=key, **check))
                    launchers[key] = fn
        torch.cuda.synchronize()
        repeats = PASSES if timeline else 1
        save_json(args.out / (args.tool + ".json"), dict(
            environment=meta["environment"], policy_sha256=meta["policy_sha256"], seed=meta["seed"],
            warmup=WARMUP, samples=SAMPLES if timeline else 1, passes=repeats, checks=checks))
        with nvtx("rowbench_suite") if timeline else nullcontext():
            for iteration in range(repeats):
                for key in (CASES if iteration % 2 == 0 else reversed(CASES)):
                    fn = launchers[key]
                    for _ in range(WARMUP):
                        fn()
                    torch.cuda.synchronize()
                    label = "_".join(map(str, key)) if timeline else "rowbench"
                    with nvtx(label):
                        for _ in range(SAMPLES if timeline else 1):
                            fn()
                        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
