"""GPU validation and benchmark protocol. Run with python -m rowbench."""
import math
import statistics as st
import time

import torch

from .backends import Case
from .plan import EPS, SEGMENT, effective


def make_case(op, m, n, seed, pattern="random"):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, n), device="cuda", generator=gen, dtype=torch.float32)
    if pattern == "zero":
        x.zero_()
    elif pattern == "constant":
        x.fill_(-1000.)
    elif pattern == "negative":
        x = -x.abs() - 1.
    elif pattern == "extreme":
        x[:, 0] = -1000.
        x[:, -1] = 1000.
    elif pattern != "random":
        raise ValueError(pattern)
    gamma = None
    if op == "rmsnorm":
        gamma = torch.rand(n, device="cuda", generator=gen, dtype=x.dtype) + 0.5
    return Case(x, gamma)


def validate(case, result):
    """Compare with independent, chunked float64 formulas on the device."""
    if result.shape != case.x.shape or result.dtype != case.x.dtype:
        raise ValueError("wrong result shape or dtype")
    gamma = None if case.gamma is None else case.gamma.double()
    abs_max = diff_sq = ref_sq = row_error = 0.
    bad = nonfinite = 0
    batch = max(1, (1 << 21) // case.n)
    for i in range(0, case.m, batch):
        x = case.x[i:i + batch].double()
        y = result[i:i + batch].double()
        if gamma is None:
            e = (x - x.amax(dim=1, keepdim=True)).exp()
            ref = e / e.sum(dim=1, keepdim=True)
            row_error = max(row_error, (y.sum(dim=1) - 1).abs().max().item())
        else:
            ref = x * gamma / (x.square().mean(dim=1, keepdim=True) + EPS).sqrt()
        diff = (y - ref).abs()
        nonfinite += (~torch.isfinite(y)).sum().item()
        bad += (diff > 1e-6 + 1e-4 * ref.abs()).sum().item()
        abs_max = max(abs_max, diff.max().item())
        diff_sq += diff.square().sum().item()
        ref_sq += ref.square().sum().item()
    passed = not (bad or nonfinite) and row_error <= 1e-4
    return dict(status="ok" if passed else "failed", bad=bad, nonfinite=nonfinite,
                max_abs=None if nonfinite else abs_max,
                rel_l2=None if nonfinite else math.sqrt(diff_sq / max(ref_sq, 1e-300)),
                row_error=row_error if gamma is None and not nonfinite else None)


def measure(calls, warmup, rounds, repeats):
    """Rotate the starting method. GPU and host timings use separate loops."""
    names = list(calls)
    samples = {name: {"event_us": [], "wall_us": []} for name in names}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for fn in calls.values():
        for _ in range(warmup):
            fn()
    for r in range(rounds):
        k = r % len(names)
        for name in names[k:] + names[:k]:
            run = calls[name]
            start.record()
            for _ in range(repeats):
                run()
            end.record()
            end.synchronize()
            samples[name]["event_us"].append(start.elapsed_time(end) * 1000 / repeats)
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            for _ in range(repeats):
                run()
            torch.cuda.synchronize()
            samples[name]["wall_us"].append((time.perf_counter_ns() - t0) / 1000 / repeats)
    for s in samples.values():
        q1, _, q3 = st.quantiles(s["event_us"], method="inclusive")
        s.update(median_us=st.median(s["event_us"]), iqr_us=q3 - q1,
                 host_us=st.median(s["wall_us"]))
    return samples


def run_shape(case, methods, rule, timing):
    records, calls = {}, {}
    for method in methods:
        if method == "multi" and case.n <= SEGMENT:
            # A one-segment launch is identical to block. Do not benchmark twice.
            continue
        actual = rule.choose(case.m, case.n) if method == "adaptive" else method
        row = dict(method=method, selected=effective(actual, case.n))
        records[method] = row
        case.out.fill_(float("nan"))
        case.work.fill_(float("nan"))
        try:
            run = case.prepare(method, rule)
            row.update(validate(case, run()))
        except Exception as exc:
            # Resource limits are a legitimate unsupported Triton shape.
            # Do not silently discard coding errors or asynchronous CUDA errors.
            if method != "triton" or type(exc).__name__ != "OutOfResources":
                raise
            row.update(status="unsupported", reason=str(exc))
            continue
        if row["status"] == "ok":
            calls[method] = run
    if calls and timing:
        for method, sample in measure(calls, **timing).items():
            records[method].update(sample)
    return list(records.values())


def profile(case, method, rule):
    run = case.prepare(method, rule)
    case.out.fill_(float("nan"))
    check = validate(case, run())
    if check["status"] != "ok":
        raise RuntimeError(check)
    for _ in range(10):
        run()
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range("rowbench"):
        run()
        torch.cuda.synchronize()
