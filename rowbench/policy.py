"""Fit a small threshold rule using calibration data only."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
from math import fsum, isfinite, log
from statistics import mean

from .plan import CALIBRATION, FIXED, OPS, SEGMENT


@dataclass(frozen=True)
class Rule:
    few_rows: int = 32
    warp_few: int = 0
    warp_many: int = 0
    multi_from: int = 0  # 0 disables the branch

    def choose(self, m, n):
        few = m <= self.few_rows
        if few and self.multi_from and n >= self.multi_from and n > SEGMENT:
            return "multi"
        if n <= (self.warp_few if few else self.warp_many):
            return "warp"
        return "block"


def candidates():
    cuts = sorted({m for m, _ in CALIBRATION})[:-1]  # Keep both groups nonempty.
    lengths = sorted({n for _, n in CALIBRATION})
    for cut, lo, hi, start in product(
        cuts, [0] + lengths, [0] + lengths,
        [0] + [n for n in lengths if n > SEGMENT],
    ):
        if start and start <= lo:
            continue
        yield Rule(cut, lo, hi, start)


def calibration_data(records):
    by_shape = {(op, m, n): {} for op, (m, n) in product(OPS, CALIBRATION)}
    for row in records:
        key = row["op"], row["m"], row["n"]
        name = row["method"]
        if row["stage"] != "calibrate" or key not in by_shape or name not in FIXED:
            raise ValueError("unexpected calibration record")
        if row["status"] != "ok" or name in by_shape[key]:
            raise ValueError(f"failed or duplicate measurement: {key} {name}")
        t, spread = row["median_us"], row["iqr_us"]
        if not (isfinite(t) and t > 0 and isfinite(spread) and spread >= 0):
            raise ValueError("invalid timing")
        by_shape[key][name] = (t, spread)
    for key, data in by_shape.items():
        if key[2] <= SEGMENT and "block" in data:
            data["multi"] = data["block"]
        if set(data) != set(FIXED):
            raise ValueError(f"incomplete calibration: {key}")
    return by_shape


def fit(records):
    data = calibration_data(records)
    fixed = {}
    costs = {}
    for op in OPS:
        fixed[op] = min(FIXED, key=lambda name: mean(
            log(data[op, m, n][name][0]) for m, n in CALIBRATION
        ))
        for m, n in CALIBRATION:
            values = data[op, m, n]
            base, noise = values["block"]
            # Discount small wins within the IQR. Count regressions in full.
            costs[op, m, n] = {
                name: log(min(base, t + max(spread, noise, 0.02 * base)) / base)
                if t < base else log(t / base)
                for name, (t, spread) in values.items()
            }

    def search(ops):
        # Block has zero cost. The three other regions are disjoint, so
        # each branch sum can be reused across many threshold combinations.
        @lru_cache(maxsize=None)
        def branch(cut, few, name, threshold):
            if threshold == 0:
                return 0.0
            return fsum(costs[op, m, n][name] for op in ops for m, n in CALIBRATION
                        if (m <= cut) == few
                        and (n <= threshold if name == "warp" else n >= threshold))

        def score(rule):
            cut = rule.few_rows
            loss = fsum((
                branch(cut, True, "warp", rule.warp_few),
                branch(cut, False, "warp", rule.warp_many),
                branch(cut, True, "multi", rule.multi_from),
            )) / (len(ops) * len(CALIBRATION))
            complexity = (int(rule.multi_from > 0) + int(rule.warp_few != rule.warp_many)
                          + int(max(rule.warp_few, rule.warp_many) > 0))
            return loss, complexity, abs(rule.few_rows - 32)

        best = min(candidates(), key=score)
        return best, score(best)[0]

    shared, combined_loss = search(OPS)
    separate = {op: search([op]) for op in OPS}
    separate_loss = mean(pair[1] for pair in separate.values())
    use_shared = combined_loss - separate_loss <= log(1.02)
    return {
        "shared": use_shared,
        "rules": {op: asdict(shared if use_shared else separate[op][0]) for op in OPS},
        "shared_candidate": asdict(shared),
        "per_op_candidates": {op: asdict(separate[op][0]) for op in OPS},
        "best_fixed": fixed,
    }
