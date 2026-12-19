"""Check kernel accounting without CUDA or Nsight installed."""
import unittest
from unittest.mock import patch

from rowbench import baseline_profile_report as profile
from rowbench.plan import BASELINE_SHAPES
from rowbench.profile_baseline import CASES, POINTS


class BaselineProfile(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(len(set(CASES)), 42)
        self.assertTrue(set(POINTS) <= set(BASELINE_SHAPES))
        self.assertEqual({m*n for m, n in POINTS[:4]}, {65536})

    def test_multikernel_forward(self):
        case = ("rmsnorm", 32, 2048, "torch")
        trace = {case: [[(0, 2000, 32, 128, "first"), (3500, 4500, 1, 32, "last")]]}
        raw = {case: dict(median_us=9, iqr_us=1, host_us=10)}
        rows = []
        for i, (grid, threads, sectors, requests) in enumerate([(32, 128, 16, 4), (1, 32, 2, 2)]):
            data = dict(grid=grid, threads=threads, ld_sectors=sectors, ld_requests=requests, st_sectors=3)
            row = {metric: data.get(k, 0) for k, metric in profile.METRICS.items()}
            row.update({"ID": i, "Kernel Name": trace[case][0][i][-1]})
            rows.append(row)
        with patch.object(profile, "CASES", [case]):
            kernels, calls = profile.combine(trace, rows, raw)
            self.assertEqual(len(kernels), 2)
            self.assertEqual(len(calls), 1)
            c = calls[0]
            self.assertEqual((c["event_us"], c["active_us"], c["span_us"], c["gap_us"]), (9, 3, 4.5, 1.5))
            self.assertEqual(c["batch_us"], 4.5)
            self.assertEqual(c["ld_sectors_per_request"], 3)
            self.assertAlmostEqual(c["sectors_bytes_per_element"], 24*32/65536)
            with self.assertRaises(ValueError):
                profile.combine(trace, list(reversed(rows)), raw)
