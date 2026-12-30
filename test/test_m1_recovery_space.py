import unittest
from itertools import combinations

import numpy as np

from strategies.m1_market import Day, QuoteBlock
from strategies.m1_recovery_space import capacity, conflict, frontier, observe, regular_days


def path(stopped):
    closes = np.array([200000, 200100, 200130, 200015, 200200, 200510, 200490])
    op = np.r_[closes[0], closes[:-1]]
    stamps = [f"2025-01-09T07:0{i}:00+00:00" for i in range(len(op))]
    quotes = QuoteBlock(stamps, op, np.maximum(op, closes), np.minimum(op, closes),
                        closes, np.full(len(op), 20))
    if stopped:
        quotes.low[5] = 198900
    day = Day("2025-01-09", quotes, np.arange(420, 427), 6, stamps[-1])
    frozen = {stamps[1]: dict(side=1, end="reversal", path="same", hit=stamps[5]),
              stamps[3]: dict(side=-1, end="reversal", path="opposite", hit=stamps[5]),
              stamps[4]: dict(side=1, end="cutoff", path="cutoff", hit=None)}
    return day, frozen


class RecoverySpaceTests(unittest.TestCase):
    def test_decomposition_keeps_losing_first_trade_and_excludes_micro_and_early(self):
        def fill(day, hour, pnl, oz=20):
            return dict(entry=f"2025-01-{day:02d}T{hour:02d}:00:00+00:00", side=-1,
                        price=100000, stop=100070, pnl=pnl, ounces=oz)
        row = regular_days([fill(1, 3, 900), fill(1, 6, -2000), fill(1, 9, 5200),
                            fill(2, 8, -1200), fill(3, 7, 10, 1)])
        self.assertEqual((row["days"], row["over"], row["retry_days"]), (2, 1, 1))
        self.assertEqual((row["capped"], row["excess"]), (800, 1200))

    def test_exhaustive_frontier_and_shared_exit_minute(self):
        legs = [dict(entry=i, exit=j, pnl=p) for i, j, p in
                ((1, 3, 400000), (3, 4, 500000), (4, 6, 600000),
                 (2, 6, 990000), (7, 9, 5000), (7, 8, 1000))]
        expected = [0]
        for n in range(1, len(legs)+1):
            feasible = [sum(t["pnl"] for t in group) for group in combinations(legs, n)
                        if all(a["exit"] < b["entry"] for a, b in zip(group, group[1:]))]
            if feasible:
                expected.append(max(feasible))
        self.assertEqual(frontier(legs), expected)
        self.assertEqual(capacity(legs)["needed"], 2)
        self.assertEqual(capacity(legs, 10000)["needed"], 1)
        self.assertIsNone(capacity([])["needed"])

    def test_stop_on_target_bar_precedes_confirmation(self):
        for stopped in (True, False):
            day, frozen = path(stopped)
            found, counts = observe(day, (), frozen, 100)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["outcome"], "stop" if stopped else "same")
            self.assertEqual(found[0]["pnl"] > 0, not stopped)
            self.assertEqual(counts["opposite"], 1)

    def test_order_conflict_boundaries(self):
        base = [(4, 1, 0, 0, 8)]
        for k, j, side, expected in ((2, 3, -1, "free"), (2, 4, -1, "later"),
                                     (4, 6, -1, "opposite"), (8, 9, 1, "same")):
            self.assertEqual(conflict((k, side, 0, 0, j), base), expected)

    def test_residual_keeps_the_original_position_and_a_stop_is_binding(self):
        for stopped in (True, False):
            day, frozen = path(stopped)
            sample = []
            observe(day, (), frozen, 100, sample)
            self.assertEqual(len(sample), 2)
            first = sample[0]
            self.assertEqual(first["immediate_exit"], day.q.stamps[4])
            self.assertEqual(first["later_exit"], day.q.stamps[5 if stopped else 6])
            self.assertEqual(first["delta"], first["later"]-first["immediate"])
            self.assertEqual(first["delta"] > 0, not stopped)
