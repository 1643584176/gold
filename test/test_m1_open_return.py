import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_open_return import OpenStudy, crossing


def sample(values, start=300):
    close = np.array(values)+200000
    op = np.r_[200000, close[:-1]]
    n = len(close)
    stamps = [str(i) for i in range(n)]
    q = QuoteBlock(stamps, op, np.maximum(close, op), np.minimum(close, op), close,
                   np.full(n, 20))
    return Day("test", q, start+np.arange(n), n-1, stamps[-1])


class OpenReturnTest(unittest.TestCase):
    def test_strict_crossing_against_leg_both_sides(self):
        for s in (1, -1):
            day = sample([s*x for x in (1, 3, 5, 4, -2, 2, -1, -4, 2, 7)])
            self.assertEqual(crossing(day, 2, 3), (7, -s))
            self.assertEqual(crossing(prefix(day, 7), 2, 3), (7, -s))
            self.assertIsNone(crossing(prefix(day, 6), 2, 3))

    def test_neither_touch_gap_nor_stop_bar_is_eligible(self):
        day = sample([1, 3, 5, 4, -2, 2, 0, -1, 1])
        self.assertIsNone(crossing(day, 2, 3))
        for offset in (6, 7):
            day = sample([1, 3, 5, 4, -2, 2, -1, -4, 2])
            day.times[offset:] += 3
            self.assertIsNone(crossing(day, 2, 3))

    def test_0545_is_a_liquidation_not_an_entry(self):
        day = sample([1, 3, 5, 4, -2, 2, -1, -4, 2], start=338)
        self.assertIsNone(crossing(day, 2, 3))

    def test_keep_regular_trade_and_skip_optional_entries_on_defense(self):
        day = sample([1, 3, 5, 4, -2, 2, -1]+[0]*65)
        early = (2, 1, 200030, 199000, 3, 199000)
        regular = (60, -1, 200000, 201000, 68, 199999)
        paths, _, guards, _, _ = OpenStudy()(day, (early, regular), 0)
        for mode, sign in (("cross", -1), ("opposite", 1)):
            self.assertEqual(paths[mode][1][:2], (7, sign))
            self.assertEqual(paths[mode][1][4], 45)
            self.assertIs(paths[mode][2], regular)
            self.assertEqual(guards[mode], (regular,))
