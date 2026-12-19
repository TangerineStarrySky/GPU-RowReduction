"""Command line entry point. CPU-only commands never import the GPU stack."""
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

from .plan import METHODS, OPS, STAGES
from .policy import Rule, fit


def arguments():
    p = argparse.ArgumentParser(prog="python3 -m rowbench", description=__doc__)
    p.add_argument("stage", choices=(*STAGES, "profile", "report"))
    p.add_argument("--out", type=Path, default=Path("runs/main"))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--op", choices=OPS, default="softmax", help="profile only")
    p.add_argument("--method", choices=METHODS, default="block", help="profile only")
    p.add_argument("--shape", nargs=2, type=int, default=[256, 1024],
                   metavar=("M", "N"), help="profile only")
    a = p.parse_args()
    if min(a.shape) < 1 or a.shape[1] > 32768 or a.shape[0] * a.shape[1] >= 2**31:
        p.error("require positive shape, N <= 32768, M*N < 2^31")
    if a.rounds < 2 or min(a.warmup, a.repeats) < 1:
        p.error("require rounds >= 2, warmup and repeats >= 1")
    return a


def environment(torch):
    from .backends import LIB
    dev = torch.cuda.get_device_properties(torch.cuda.current_device())
    nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, check=True)
    driver = None
    if shutil.which("nvidia-smi"):
        query = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                                "--format=csv,noheader"], text=True, capture_output=True)
        if query.returncode == 0 and query.stdout.strip():
            driver = query.stdout.splitlines()[0]
    return dict(gpu=dev.name, driver=driver, sm_count=dev.multi_processor_count, memory=dev.total_memory,
                capability=[dev.major, dev.minor], torch=str(torch.__version__),
                cuda=torch.version.cuda, python=platform.python_version(),
                nvcc=nvcc.stdout.strip(), library_sha256=hashlib.sha256(LIB.read_bytes()).hexdigest())


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(a, torch):
    from .experiment import make_case, profile, run_shape
    from .backends import library
    library()
    if a.stage == "profile":
        methods = (a.method,)
    else:
        shapes, methods = STAGES[a.stage]
    if "torch" in methods and not hasattr(torch.nn.functional, "rms_norm"):
        raise SystemExit("This experiment needs torch.nn.functional.rms_norm.")
    env = environment(torch)
    if "triton" in methods:
        try:
            import triton
        except ImportError as exc:
            raise SystemExit(f"Triton required for {a.stage}: {exc}") from exc
        env["triton"] = triton.__version__
    policy_path = a.out / "policy.json"
    rules = {}
    if a.stage == "test" or (a.stage == "profile" and a.method == "adaptive"):
        if not policy_path.exists():
            raise SystemExit("Run calibrate first, using the same --out.")
        policy = json.loads(policy_path.read_text())
        raw = (a.out / "calibrate.jsonl").read_bytes()
        if policy["calibration_sha256"] != hashlib.sha256(raw).hexdigest():
            raise SystemExit("Calibration file changed. Use the original run directory.")
        if policy["environment"] != env:
            raise SystemExit("GPU, library or toolchain changed. Calibrate in a new --out.")
        rules = {op: Rule(**rule) for op, rule in policy["rules"].items()}
    if a.stage == "profile":
        case = make_case(a.op, *a.shape, a.seed)
        profile(case, a.method, rules.get(a.op))
        return

    a.out.mkdir(parents=True, exist_ok=True)
    file = a.out / f"{a.stage}.jsonl"
    if file.exists() or (a.stage == "calibrate" and policy_path.exists()):
        raise SystemExit(f"Preserving existing run in {a.out}. Choose another --out.")
    timing = dict(warmup=a.warmup, rounds=a.rounds, repeats=a.repeats)
    patterns = ("random", "zero", "constant", "negative", "extreme") if a.stage == "check" else ("random",)
    metadata = dict(environment=env, timing=timing, seed=a.seed)
    if rules:
        metadata["policy_sha256"] = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    save_json(file.with_suffix(".json"), metadata)
    records = []
    with file.open("x", encoding="utf-8") as out:
        for op in OPS:
            for m, n in shapes:
                for pattern in patterns:
                    case = make_case(op, m, n, a.seed, pattern)
                    rows = run_shape(case, methods, rules.get(op), None if a.stage == "check" else timing)
                    del case
                    for row in rows:
                        row.update(stage=a.stage, op=op, m=m, n=n, pattern=pattern)
                        out.write(json.dumps(row, allow_nan=False) + "\n")
                        records.append(row)
                    out.flush()
                    print(op, m, n, pattern, " ".join(
                        f"{r['method']}={r['median_us']:.3f}us" if "median_us" in r
                        else f"{r['method']}={r['status']}" for r in rows), flush=True)
    if any(r["status"] == "failed" for r in records):
        raise SystemExit(f"Correctness check failed. Inspect {file}.")
    if a.stage == "calibrate":
        policy = fit(records)
        policy.update(environment=env, calibration_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        save_json(policy_path, policy)
        print("Frozen policy:", policy["rules"])


def main():
    a = arguments()
    if a.stage == "report":
        from .report import report
        report(a.out)
        return
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(f"GPU dependencies missing: {exc}. See README.md.") from exc
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable. Use make test for CPU checks.")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run(a, torch)


if __name__ == "__main__":
    main()
