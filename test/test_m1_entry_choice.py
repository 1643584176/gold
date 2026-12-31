import unittest

import numpy as np

from strategies.m1_entry_choice import MODES, plans, select, signals
from strategies.m1_execution import order
from strategies.m1_market import Day, QuoteBlock, prefix


def sample():
    stamps = [f"2025-10-14T06:0{n}:00+00:00" for n in range(9)]
    bid = np.full(9, 200000)
    q = QuoteBlock(stamps, bid, bid+20, bid-20, bid.copy(), np.full(9, 30))
    q.low[3] -= 1200
    q.high[3] += 1200
    return Day(stamps[0][:10], q, np.arange(360, 369), 8, stamps[-1])


class EntryChoiceTest(unittest.TestCase):
    def test_no_second_signal_keeps_the_day_empty(self):
        day = sample()
        paths, _, primary, _, _ = plans(day, (order(day, 1, 1),), 0)
        for m in MODES:
            if m.startswith("second"):
                self.assertEqual((paths[m], primary[m]), ((), ()))

    def test_each_comparison_uses_one_slot_and_its_own_side(self):
        day = sample()
        for s in (1, -1):
            base = (order(day, 1, s), order(day, 5, s))
            paths, _, primary, _, _ = plans(day, base, 0)
            for key, k in (("first", 1), ("second", 5)):
                for label, expected in (("", s), ("_flip", -s), ("_long", 1), ("_short", -1)):
                    m = key+label
                    self.assertIs(paths[m], primary[m])
                    self.assertEqual(len(paths[m]), 1)
                    self.assertEqual(paths[m][0][:2], (k, expected))

    def test_only_closed_quotes_can_confirm_a_paper_loss(self):
        day = sample()
        base = (order(day, 1, 1), order(day, 5, 1))
        stream = signals(day, base)
        self.assertEqual(select(prefix(day, 5), stream, 1, True), (5, -1, 1000))
        day.q.low[3] = 200000
        day.q.low[5] = 190000
        self.assertIsNone(select(prefix(day, 5), stream, 1, False))

    def test_early_fill_does_not_supply_a_regular_slot(self):
        day = sample()
        day.times[1] = 330
        base = (order(day, 1, 1), order(day, 5, -1))
        paths = plans(day, base, 0)[0]
        self.assertEqual(paths["first"][0][:2], (5, -1))
        self.assertFalse(paths["second"])
