import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_two_directions import Major, direction, exit_at, resumption


def session(prices):
    stamps = [str(i) for i in range(len(prices))]
    values = np.array(prices)
    q = QuoteBlock(stamps, values, values, values, values, np.full(len(values), 20))
    return Day("test", q, np.arange(len(values))+360, len(values)-1, stamps[-1])


class DirectionsTest(unittest.TestCase):
    def test_large_retracement_does_not_reverse_on_loss_of_support(self):
        for side in (1, -1):
            prices = [300000+side*x for x in (0, 5000, 2000, 4200, 5010, 3000, 1999, 2100)]
            day = session(prices)
            actual = Major().scan(day)
            self.assertEqual([direction(r) for r in actual], [0, 0, 0, 0, side, side, 0])
            self.assertEqual(actual[4][1], prices[2])
            for i in range(1, day.cutoff+1):
                self.assertEqual(Major().scan(prefix(day, i)), actual[:i])

    def test_carry_across_sessions_but_not_a_missing_intraday_quote(self):
        first = session([300000, 305000, 302000, 304000, 300000])
        next_day = session([306000, 305000, 304000, 306000])
        next_day.times[2:] += 5
        large = Major()
        large.scan(first)
        self.assertEqual([direction(r) for r in large.scan(next_day)], [1, 1, 0])

    def test_require_an_unbroken_large_trend_and_new_small_break(self):
        day = session([300000]*7)
        up, down = (1, 0, 0, 0), (-1, 0, 0, 1)
        small = [up, down, down, None, (1, 0, 0, 4), None]
        big = [up]*6
        self.assertEqual(resumption(day, big, small, 0), (5, 1))
        self.assertIsNone(resumption(day, big, small, 2))
        big[2] = None
        self.assertIsNone(resumption(day, big, small, 0))

    def test_small_move_alone_cannot_exit_or_reuse_pre_entry_signal(self):
        day = session([300000]*7)
        up, down = (1, 0, 0, 0), (-1, 0, 0, 2)
        small = [None, None, down, down, down, down]
        big = [up, up, up, None, down, down]
        self.assertEqual(exit_at(day, big, small, (1, 1, 0, 0, 6)), 5)
        self.assertIsNone(exit_at(day, big, small, (3, 1, 0, 0, 6)))
        self.assertIsNone(exit_at(day, big, small, (1, 1, 0, 0, 4)))
