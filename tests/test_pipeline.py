"""Synthetic timings are for logic tests only. No GPU required."""
from contextlib import redirect_stdout
import csv
import io
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rowbench.plan import (
    BASELINE_SHAPES, CALIBRATION, CONTROLS, HOLDOUT, IRREGULAR_HOLDOUT,
    REGULAR_HOLDOUT, OPS, FIXED, SEGMENT, STAGES,
    effective, methods_for,
)
from rowbench.policy import Rule, fit
from rowbench.supplement import digest, load_plan
from rowbench.report import baseline_rows, compare, paired_rows, report


def samples(stage, chosen=None, noise=0.1):
    shapes, methods = STAGES[stage]
    for op in OPS:
        for m, n in shapes:
            for method in methods:
                if method == "multi" and n <= SEGMENT:
                    continue
                path = method
                if method == "adaptive":
                    path = Rule(**chosen["rules"][op]).choose(m, n)
                times = {"warp": 4 if n <= 256 else 20,
                         "block": 10, "multi": 5 if m <= 32 and n >= 4096 else 20}
                t = times.get(effective(path, n), 12)
                yield dict(stage=stage, op=op, m=m, n=n, method=method, selected=path,
                           median_us=t, iqr_us=noise, host_us=t + 1, status="ok")


class Protocol(unittest.TestCase):
    def test_followup_uses_local_calibration(self):
        # A different device may legitimately prefer Block for every shape.
        records = list(samples("calibrate"))
        for r in records:
            r["median_us"] = 1 if r["method"] == "block" else 10
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            raw = source / "calibrate.jsonl"
            raw.write_text("".join(json.dumps(r) + "\n" for r in records))
            policy = dict(fit(records), environment={}, calibration_sha256=digest(raw))

            def freeze():
                path = source / "policy.json"
                path.write_text(json.dumps(policy))
                (source / "test.json").write_text(json.dumps(
                    {"policy_sha256": digest(path), "environment": {}}))

            freeze()
            _, rules = load_plan(source)
            self.assertTrue(all(rule.choose(384, 128) == "block" for rule in rules.values()))
            policy["rules"]["softmax"]["warp_many"] = 1536
            freeze()
            with self.assertRaisesRegex(ValueError, "frozen rules"):
                load_plan(source)

    def test_shape_partition(self):
        self.assertEqual((len(CALIBRATION), len(HOLDOUT)), (150, 40))
        self.assertTrue(set(BASELINE_SHAPES) <= set(CALIBRATION))
        self.assertEqual(len(set(CALIBRATION + HOLDOUT)), 190)
        self.assertEqual((len(REGULAR_HOLDOUT), len(IRREGULAR_HOLDOUT)), (28, 12))
        self.assertEqual(len(CONTROLS), 10)
        for (m, n), (cm, cn) in CONTROLS.items():
            self.assertIn((cm, cn), REGULAR_HOLDOUT)
            self.assertEqual(abs(m - cm) + abs(n - cn), 1)
        self.assertFalse(set(CALIBRATION) & set(HOLDOUT))
        self.assertEqual(effective("multi", 2048), "block")
        self.assertEqual(effective("multi", 2049), "multi")

    def test_two_experiments(self):
        self.assertEqual(methods_for("baseline"), ("naive", "triton", "torch"))
        self.assertEqual(methods_for("calibrate"), ("warp", "block", "multi"))
        self.assertEqual(methods_for("test"), ("naive", "warp", "block", "multi", "adaptive"))
        self.assertEqual(len(BASELINE_SHAPES), 48)
        self.assertFalse(set(BASELINE_SHAPES) & set(HOLDOUT))
        records = list(samples("baseline"))
        self.assertEqual(len(baseline_rows(records)), 96)
        self.assertEqual(len(records), 288)
        self.assertEqual(len(list(samples("calibrate"))), 740)
        with self.assertRaisesRegex(ValueError, "incomplete baseline"):
            baseline_rows(records[:-1])
        with self.assertRaisesRegex(ValueError, "unknown baseline method"):
            baseline_rows([{**records[0], "method": "adaptive"}])
        policy = fit(samples("calibrate"))
        wrong = [{**r, "method": "torch"} for r in samples("test", policy)]
        with self.assertRaisesRegex(ValueError, "unknown method"):
            compare(wrong, policy)

    def test_naive_is_a_baseline_only(self):
        for stage in ("smoke", "check", "test"):
            self.assertIn("naive", methods_for(stage))
        self.assertNotIn("naive", methods_for("calibrate"))
        policy = fit(samples("calibrate"))
        data = list(samples("test", policy))
        # Even if naive happens to win, it cannot enter the parallel oracle.
        for row in data:
            if row["method"] == "naive":
                row.update(median_us=1, host_us=2)
        details, summary = compare(data, policy)
        for row in details:
            self.assertEqual(row["naive_speedup"], 1 / row["adaptive_us"])
            self.assertIn(row["fastest"], FIXED)
            self.assertNotEqual(row["selected"], "naive")
        self.assertTrue(all(s["geomean_vs_naive"] < 1 for s in summary))
        with self.assertRaisesRegex(ValueError, "incomplete holdout"):
            compare([r for r in data if r["method"] != "naive"], policy)

    def test_fit_and_holdout(self):
        policy = fit(samples("calibrate"))
        self.assertTrue(policy["shared"])
        rule = Rule(**policy["rules"]["softmax"])
        self.assertEqual(rule.choose(16, 128), "warp")
        self.assertEqual(rule.choose(16, 8192), "multi")
        self.assertEqual(rule.choose(128, 8192), "block")
        self.assertEqual(rule.choose(128, 2048), "block")
        data = list(samples("test", policy))
        details, summaries = compare(data, policy)
        self.assertEqual(len(data), 358)
        self.assertEqual(sum((r["m"], r["n"]) in IRREGULAR_HOLDOUT for r in data), 110)
        self.assertEqual(len(details), 80)
        self.assertEqual([(r["subset"], r["count"]) for r in summaries],
                         [("regular", 28), ("irregular", 12)] * 2)
        pairs = paired_rows(details)
        self.assertEqual(len(pairs), 100)
        edge = next(r for r in pairs if r["method"] == "multi" and r["n"] == 2049)
        self.assertEqual((edge["control_path"], edge["path"]), ("block", "multi"))
        self.assertFalse(edge["within_iqr"])
        self.assertTrue(any(r["within_iqr"] for r in pairs))
        self.assertTrue(all(r["geomean_vs_fixed"] > 1 for r in summaries))
        with self.assertRaises(ValueError):
            compare(data[:-1], policy)
        with self.assertRaises(ValueError):
            fit(data)

    def test_dense_row_boundary(self):
        rows = list(samples("calibrate"))
        for r in rows:
            if r["method"] == "multi" and r["m"] == 48 and r["n"] >= 4096:
                r["median_us"] = 5
        self.assertEqual(fit(rows)["rules"]["softmax"]["few_rows"], 48)

    def test_separate_rules(self):
        rows = list(samples("calibrate"))
        for r in rows:
            if r["op"] == "rmsnorm" and r["method"] == "block":
                r["median_us"] = 1
        policy = fit(rows)
        self.assertFalse(policy["shared"])
        self.assertEqual(Rule(**policy["rules"]["rmsnorm"]).choose(8, 64), "block")

    def test_noise_and_bad_inputs(self):
        rows = list(samples("calibrate", noise=50))
        self.assertEqual(Rule(**fit(rows)["rules"]["softmax"]), Rule())
        for invalid in [rows[:-1], rows + rows[:1], [{**rows[0], "status": "failed"}] + rows[1:]]:
            with self.assertRaises(ValueError):
                fit(invalid)

    def test_baseline_report_without_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            rows = list(samples("baseline"))
            next(r for r in rows if r["method"] == "triton").update(
                status="unsupported", median_us=None)
            (out / "baseline.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            with redirect_stdout(io.StringIO()):
                report(out)
            with (out / "baseline.csv").open() as f:
                data = list(csv.DictReader(f))
            self.assertEqual(len(data), 96)
            self.assertEqual(set(data[0]), {"op", "m", "n", "naive_us", "triton_us", "torch_us"})
            self.assertEqual(data[0]["triton_us"], "")
            self.assertGreater((out / "baseline.pdf").stat().st_size, 0)
            self.assertFalse((out / "cuda_speedup.pdf").exists())

    def test_cuda_report_without_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            calib = out / "calibrate.jsonl"
            def write(p, rows):
                p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            write(calib, samples("calibrate"))
            policy = fit(samples("calibrate"))
            policy["calibration_sha256"] = hashlib.sha256(calib.read_bytes()).hexdigest()
            (out / "policy.json").write_text(json.dumps(policy))
            digest = hashlib.sha256((out / "policy.json").read_bytes()).hexdigest()
            (out / "test.json").write_text(json.dumps({"policy_sha256": digest}))
            write(out / "test.jsonl", samples("test", policy))
            with redirect_stdout(io.StringIO()):
                report(out)
            for name in ["holdout.csv", "pairs.csv", "summary.csv", "calibration.pdf",
                         "cuda_speedup.pdf", "irregular.pdf"]:
                self.assertGreater((out / name).stat().st_size, 0)
            for name in ["holdout.csv", "summary.csv"]:
                columns = (out / name).read_text().splitlines()[0]
                self.assertNotIn("torch", columns)
                self.assertNotIn("triton", columns)
            self.assertFalse((out / "baseline.pdf").exists())
            self.assertFalse((out / "latency.pdf").exists())
            calib.write_text("")
            with self.assertRaises(ValueError):
                report(out)


if __name__ == "__main__":
    unittest.main()
