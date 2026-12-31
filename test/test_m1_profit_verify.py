import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_opening_value import combine, first, policy, reference
from strategies.m1_profit_comparison import score
from strategies.m1_profit_verify import close_index
from strategies.m1_reclaimed_lines import Reclaims, pair


def session(prices):
    stamps = [f"2025-01-03T01:{i:02d}:00+00:00" for i in range(len(prices))]
    v = np.array(prices, dtype=np.int64)
    q = QuoteBlock(stamps, v.copy(), v.copy(), v.copy(), v.copy(), np.full(len(v), 20))
    return Day("2025-01-03", q, np.arange(len(v))+60, len(v)-1, stamps[-1])


class ProfitCheckTest(unittest.TestCase):
    def test_absolute_profit_and_incremental_gain_have_different_best_months(self):
        base = {"2025-01-01": 1000, "2025-02-03": 0, "2025-02-04": 0}
        daily = {"2025-01-01": 990, "2025-02-03": 50, "2025-02-04": 30}
        row = score(daily, base)
        self.assertEqual(row["delta"], 70)
        self.assertEqual(row["minus_month"], -10)
        self.assertEqual(row["one_less_month"], 80)

    def test_median_excludes_cutoff_and_uses_previous_date_only(self):
        day = session([1030, 1040, 1010, 1020, 990])
        self.assertEqual(reference(day), (day.date, 2060, 20))
        self.assertIsNone(first(day, reference(day)))
        day.q.spread[0] = 40
        prior = ("2025-01-02", 2140, 20)
        self.assertEqual(first(day, prior), (2, -1))
        self.assertEqual(first(prefix(day, 2), prior), (2, -1))
        day.times[2:] += 1
        self.assertEqual(first(day, prior), (3, -1))

    def test_zone_and_fill_conflicts(self):
        self.assertEqual(policy("buy", 0), 1)
        for side in (-1, 1):
            self.assertEqual(policy("follow", side), side)
            self.assertEqual(policy("fade", side), -side)
        base = ((5, 1, 0, 0, 10), (20, -1, 0, 0, 24))
        self.assertIs(combine(base, (5, 1, 0, 0, 7)), base)
        early = (1, 1, 0, 0, 5)
        self.assertEqual(combine(base, early), (early, base[1]))
        self.assertEqual(combine(base, (1, 1, 0, 0, 4))[1:], base)

    def test_close_at_next_open_mirrored_and_canceled(self):
        for side in (1, -1):
            day = session([10000+side*x for x in (0, 0, -60, -100, 40, 20)])
            big = [(side, 10000-60*side)]*6
            small = [(-side, 10000+80*side, None, 0)]*6
            self.assertEqual(close_index(day, big, small, 1, side, 5), 3)
            self.assertEqual(close_index(prefix(day, 3), big[:3], small[:3], 1, side, 3), 3)
            self.assertIsNone(close_index(day, big, small, 1, side, 2))
            day.q.close[1] = 10000+side*80
            self.assertIsNone(close_index(day, big, small, 1, side, 5))

    def test_first_fresh_disagreement_and_quote_gap(self):
        day = session([10000, 10000, 10000, 9900, 9800, 9900])
        big = [(1, 9950)]*6
        small = [None, None, (-1, 10100, None, 2), None, None, None]
        self.assertEqual(close_index(day, big, small, 1, 1, 5), 4)
        day.times[3:] += 1
        self.assertIsNone(close_index(day, big, small, 1, 1, 5))

    def test_prior_two_levels_are_frozen_before_turn(self):
        for value, label in [(10140, "part"), (10040, "full"), (10240, "none")]:
            engine = Reclaims()
            engine.unseen[1] = [(-10200, "x", "a"), (-10100, "y", "b")]
            day = session([10000, 10101, 10301, value, value, value])
            last = engine.scan(day)[-1]
            self.assertEqual(last["recovery"]["lines"], [10100, 10200])
            self.assertEqual(last["recovery"]["group"], label)
            self.assertFalse(any(pair([last]).values()))


if __name__ == "__main__":
    unittest.main()
