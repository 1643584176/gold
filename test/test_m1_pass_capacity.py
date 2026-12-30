import unittest
from datetime import date, timedelta
from fractions import Fraction
from functools import lru_cache

import numpy as np

from strategies.m1_confirmation_capacity import bounds, confirmations
from strategies.m1_market import session
from strategies.m1_pass_capacity import calendar, capacity, unlimited


def exhaustive(bid, spread, extra, left, slots):
    best = 0
    if slots:
        for i in range(left, len(bid)):
            for j in range(i+1, len(bid)):
                gain = max(bid[j]-bid[i]-spread[i], bid[i]-bid[j]-spread[j])
                best = max(best, 20*(gain-40-extra)+exhaustive(bid, spread, extra, j, slots-1))
    return best


def dates(values):
    start = date(2020, 1, 1)
    return {(start+timedelta(days=i)).isoformat(): {"k": v}
            for i, v in enumerate(values) if v is not None}


class CapacityTest(unittest.TestCase):
    def test_entry_permissions_do_not_restrict_exits(self):
        buy = np.array([100, 500, 250, 210, 410])
        sell = buy-60
        self.assertEqual(unlimited(buy, sell, [1, -1, 0, 0, 0]), 340+230)
        self.assertEqual(unlimited(buy, sell, [-1, 1, 0, 0, 0]), 0)
        self.assertEqual(unlimited(buy, sell, [0, 0, 0, 0, 0]), 0)

    def test_confirmation_after_gap_and_before_liquidation(self):
        prices = [2000, 2001, 1999, 2004, 2003, 2001, 2004, 2000]
        day = session([[f"2024-06-03T07:0{i}:00+00:00", p, p, p, p, 1, 20]
                       for i, p in enumerate(prices)])._replace(cutoff=7)
        day.times[3:] += 2
        sides = confirmations(day, 100)
        self.assertEqual(sides, [0, 1, 0, 0, -1, 0, 0])
        result = bounds(day, sides)
        self.assertEqual(result["follow_0"], 20*(500-60+100-60))
        self.assertEqual(result["either_40"], 20*(500-100+300-100))

    def test_buy_sell_prices_reversals_and_costs(self):
        for bid in ([100, 390, 150, 300, 102, 490], [520, 210, 211, 200, 400, 150]):
            spread = [50, 30, 55, 20, 33, 80]
            for extra in (0, 20, 40):
                result = capacity(np.array(bid), np.array(spread), extra, (1, 2, 3, 4, 5))
                for n in range(1, 6):
                    self.assertEqual(result[str(n)], exhaustive(bid, spread, extra, 0, n))
                self.assertEqual(result["unlimited"], result["5"])

    def test_timeouts_and_opening_dates(self):
        sample = [100, None, 0, 0]+[None]*10+[100, 0, 0, 0]
        result = calendar(dates(sample), "2020-01-01", "k", target=100)["offsets"][0]
        self.assertEqual((result["wins"], result["timeouts"]), (1, 1))
        for n in (7, 8):
            results = calendar(dates([100]*n), "2020-01-01", "k", target=100)["offsets"]
            self.assertEqual(results[0]["wins"], n//4)
            self.assertIsNone(results[-1]["rate"])

    def test_ratio_against_all_reachable_pairs(self):
        values = [0, 60, None, 55, 30, 40, 10, None, 30, 70, 30, 30, 0, 15]*3+[40, 90]

        @lru_cache(None)
        def pairs(first, due):
            if due >= len(values):
                result = {(0, 0)}
            else:
                result = {(w, f+1) for w, f in pairs(due, due+14)}
            for j in range(first, min(due, len(values))):
                available = [v for v in values[first:j+1] if v is not None]
                if values[j] is not None and len(available) >= 4 and sum(available) >= 130:
                    result.update((w+1, f) for w, f in pairs(j+1, j+14))
            return result

        for i, r in enumerate(calendar(dates(values), "2020-01-01", "k", target=130)["offsets"]):
            choices = pairs(i, i+14)
            self.assertIn((r["wins"], r["timeouts"]), choices)
            self.assertEqual(Fraction(r["wins"], r["ended"]),
                             max(Fraction(w, w+f) for w, f in choices))
