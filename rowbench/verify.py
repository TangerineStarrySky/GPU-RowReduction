"""Verify the published exp01 data and reproduce the timing tables without a GPU."""
import csv
from contextlib import redirect_stdout
from io import StringIO
from math import isclose
from pathlib import Path
from shutil import copyfile
from statistics import geometric_mean, median
from tempfile import TemporaryDirectory

from . import refine_report, supplement_report
from .plan import OPS
from .report import report
from .supplement import digest

SOURCE = Path(__file__).resolve().parents[1] / "runs" / "exp01"


def check_table(saved, rebuilt):
    with saved.open(newline="") as a, rebuilt.open(newline="") as b:
        for line, (left, right) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True), 1):
            for x, y in zip(left, right, strict=True):
                if x == y:
                    continue
                try:
                    if isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-12):
                        continue
                except ValueError:
                    pass
                raise ValueError(f"{saved.name}:{line}: expected {x}, got {y}")


def print_results(directory):
    with (directory / "baseline.csv").open() as f:
        base = list(csv.DictReader(f))
    with (directory / "refined/triples.csv").open() as f:
        triples = list(csv.DictReader(f))
    with (directory / "refined/shapes.csv").open() as f:
        cases = list(csv.DictReader(f))
    print("op       naive/triton  naive/torch  naive/block  naive/refined  block/refined  original/refined")
    for op in OPS:
        baseline = [r for r in base if r["op"] == op]
        validation = [r for r in cases if r["op"] == op]
        speedups = [geometric_mean(float(r["naive_us"]) / float(r[k]) for r in baseline)
                    for k in ("triton_us", "torch_us")]
        # Pair within each pass before taking the median and averaging across shapes.
        ratios = {}
        for r in triples:
            if r["op"] == op:
                ratios.setdefault((r["m"], r["n"]), []).append(float(r["naive_us"]) / float(r["block_us"]))
        speedups.append(geometric_mean(median(v) for v in ratios.values()))
        for k in ("naive_ratio", "block_ratio", "original_ratio"):
            speedups.append(geometric_mean(float(r[k]) for r in validation))
        print(f"{op:8} {speedups[0]:12.2f} {speedups[1]:12.2f} {speedups[2]:12.2f} "
              f"{speedups[3]:14.2f} {speedups[4]:14.3f} {speedups[5]:17.3f}")


def main():
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        tables = []
        entries = (SOURCE / "SHA256SUMS").read_text().splitlines()
        for line in entries:
            expected, name = line.split("  ", 1)
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Invalid manifest entry: {name}")
            file = SOURCE / name
            if digest(file) != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            if name.startswith("nsight-"):
                continue
            if file.suffix in (".json", ".jsonl"):
                (work / name).parent.mkdir(parents=True, exist_ok=True)
                copyfile(file, work / name)
            elif file.suffix == ".csv":
                tables.append(name)
        print(f"Checksums verified: {len(entries)} files.")
        with redirect_stdout(StringIO()):
            report(work)
        supplement_report.report(work, work / "supplement")
        refine_report.report(work, work / "refined")
        for name in tables:
            check_table(SOURCE / name, work / name)
        print(f"Reproduced {len(tables)} timing tables. Ratios above one favor the denominator.")
        print_results(work)


if __name__ == "__main__":
    main()
