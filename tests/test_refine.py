"""CPU-only protocol checks for the exp01 extension."""
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from rowbench.plan import FIXED, OPS
from rowbench.refine import (Bands, METHODS, ORDERS, TRAIN, VALIDATION,
                             check_plan, fit_bands, order_cases)
from rowbench.refine_report import load_pass, paired, summaries


class RefinedProtocol(unittest.TestCase):
    def test_split(self):
        check_plan()
        self.assertEqual(len(TRAIN), 240)
        self.assertEqual(len(VALIDATION), 72)
        for order in ORDERS:
            self.assertCountEqual(order_cases(order, 2026), product(OPS, VALIDATION))

    def test_fit_and_boundaries(self):
        target = Bands((48, 512), (0, 384, 1536), (8192, 0, 0))
        table = {}
        for op, (m, n), name in product(OPS, TRAIN, FIXED):
            winner = target.choose(m, n) if op == "softmax" else "block"
            table[op, m, n, name] = (1 if name == winner else 10, .01)
        rule = fit_bands(table, "softmax")
        self.assertEqual(rule.cuts, target.cuts)
        self.assertEqual(rule.multi_min, target.multi_min)
        # 384 lies between 256 and 512 on the calibration grid.
        self.assertEqual(rule.warp_max, (0, 256, 1536))
        self.assertEqual(rule.choose(48, 8192), "multi")
        self.assertEqual(rule.choose(48, 2048), "block")
        self.assertEqual(rule.choose(512, 1024), "block")
        self.assertEqual(rule.choose(513, 1536), "warp")
        other = fit_bands(table, "rmsnorm")
        self.assertTrue(all(other.choose(m, n) == "block" for m, n in TRAIN))

    def test_variation_discount(self):
        table = {("softmax", m, n, name): (9 if name == "warp" else 10, 2)
                 for (m, n), name in product(TRAIN, FIXED)}
        self.assertEqual(fit_bands(table, "softmax").warp_max, (0, 0, 0))

    def test_independent_time_and_robust_ratios(self):
        data = {}
        for order, t in zip(ORDERS, [2., 4., 100.]):
            data[order] = {}
            for op, (m, n) in product(OPS, VALIDATION):
                data[order][op, m, n] = {
                    name: dict(selected="block", median_us=v, iqr_us=.1, host_us=v)
                    for name, v in zip(METHODS, (16, 6, 8, t))}
        cases, passes = paired(data)
        self.assertEqual(len(passes), 432)
        self.assertTrue(all(r["original_ratio"] == 2 and not r["changed"] for r in cases))
        stats = summaries(cases)
        self.assertEqual({r["subset"] for r in stats}, {"all", "unchanged", "uses_block"})
        self.assertAlmostEqual(stats[0]["block_ratio"], 1.5)

    def test_detect_missing_pass(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            (out / "forward.jsonl").write_text("")
            with self.assertRaises(ValueError):
                load_pass(out, "forward", {"seed": 2026}, {}, {})
