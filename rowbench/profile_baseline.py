"""Profile the three unoptimized baseline APIs on matching exp01 inputs."""
import argparse
import json
from contextlib import nullcontext
from itertools import product
from pathlib import Path

from .__main__ import environment, save_json
from .plan import BASELINE, BASELINE_SHAPES, OPS
from .supplement import digest

# First four hold element count fixed. Last three cover short, medium and large workloads.
POINTS = [(8, 8192), (32, 2048), (64, 1024), (256, 256),
          (4096, 64), (256, 1024), (4096, 4096)]
CASES = [(op, m, n, name) for op, (m, n), name in product(OPS, POINTS, BASELINE)]
PASSES = 3
SAMPLES = 20
WARMUP = 10


def main():
    import torch
    import triton
    from .experiment import make_case, validate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=("nsys", "ncu"))
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.source / "baseline.json").read_text())
    timeline = args.tool == "nsys"
    nvtx = torch.cuda.nvtx.range
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        env = dict(environment(torch), triton=triton.__version__)
        if env != meta["environment"] or not set(POINTS) <= set(BASELINE_SHAPES):
            raise ValueError("Baseline cases or environment changed")
        launchers, checks = {}, []
        for op, (m, n) in product(OPS, POINTS):
            case = make_case(op, m, n, meta["seed"])
            for method in BASELINE:
                key = (op, m, n, method)
                call = case.prepare(method)
                case.out.fill_(float("nan"))
                stats = validate(case, call())
                if stats["status"] != "ok":
                    raise ValueError((key, stats))
                checks.append(dict(case=key, **stats))
                launchers[key] = call
        torch.cuda.synchronize()
        passes = PASSES if timeline else 1
        samples = SAMPLES if timeline else 1
        save_json(args.out / (args.tool + ".json"), dict(
            environment=env, baseline_sha256=digest(args.source / "baseline.jsonl"),
            seed=meta["seed"], warmup=WARMUP, passes=passes, samples=samples, checks=checks))
        with nvtx("baseline_suite") if timeline else nullcontext():
            for p in range(passes):
                for key in (CASES if p % 2 == 0 else reversed(CASES)):
                    call = launchers[key]
                    for _ in range(WARMUP):
                        call()
                    torch.cuda.synchronize()
                    label = "_".join(map(str, key)) if timeline else "rowbench"
                    with nvtx(label):
                        for _ in range(samples):
                            call()
                        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
