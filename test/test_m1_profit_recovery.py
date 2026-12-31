import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock
from strategies.m1_profit_recovery import accepted, describe, path


def sample(moves, side):
    prices = np.array([0]+moves+[0])*side+10000-(20 if side < 0 else 0)
    marks = prices[1:-1]
    op = np.r_[prices[0], prices[:-1]]
    stamps = [str(i) for i in range(len(op))]
    q = QuoteBlock(stamps, op, np.maximum(op, prices), np.minimum(op, prices),
                   prices, np.full(len(op), 20))
    day = Day("example", q, np.arange(len(op))+400, len(op)-1, stamps[-1])
    market = op+(20 if side < 0 else 0)
    trade = (1, side, 10000, 10000-side*100, day.cutoff, int(market[-1]), market,
             (side*(marks+(20 if side < 0 else 0)-10000)-30)*20)
    return day, trade


class RecoveryTest(unittest.TestCase):
    def test_recovery_is_not_an_exit_and_equality_does_not_break_the_trough(self):
        r = path(np.array([200, 180, 120, 100, 180, 100, 99, 250]), 2, 180)
        self.assertEqual((r["first"], r["regained"], r["trough"], r["broken"]),
                         ("regain", 4, 100, 6))
        self.assertFalse(r["new_high"])
        self.assertTrue(accepted(r, "no_high"))
        self.assertFalse(accepted(r, "new_high"))

    def test_cost_wins_the_race_even_if_a_later_recovery_makes_a_high(self):
        for p in ([200, 30, 210, 20], [200, 80, 25, 210, 10]):
            r = path(np.array(p), 1, 180)
            self.assertEqual(r["first"], "cost")
            self.assertIsNone(r["broken"])
            self.assertFalse(accepted(r, "retest"))

    def test_cost_never_seen_and_no_recovery(self):
        r = path(np.array([180, 140, 80, 45]), 1, 180)
        self.assertEqual(r["first"], "exit")
        self.assertIsNone(r["trough"])
        self.assertFalse(accepted(r, "retest"))

    def test_both_sides_use_tradable_prices_and_next_open(self):
        for side in (1, -1):
            day, trade = sample([160]*15+[150, 130, 160, 161, 129, 400], side)
            row = describe(day, trade, None)
            self.assertTrue(accepted(row, "new_high"))
            self.assertFalse(accepted(row, "no_high"))
            self.assertEqual(row["minutes"], 2)
            self.assertEqual(row["waiting_delta"], 200)
            self.assertEqual(row["broken"]["time"], "20")
            self.assertEqual(row["decision"], 21)
            self.assertEqual(row["broken"]["realized"], (129-30)*20)
            self.assertEqual(row["low_mark"], 2000)
            self.assertFalse(row["gap"])
            day.times[17:] += 2
            self.assertTrue(describe(day, trade, None)["gap"])

    def test_target_exit_removes_later_observations(self):
        day, trade = sample([160]*15+[150, 130, 160, 161, 129], 1)
        fill = dict(exit="18", pnl=2000, balance=11000000)
        row = describe(day, trade, fill)
        self.assertEqual(row["remaining"], 2000)
        self.assertEqual(row["first"], "exit")
        self.assertIsNone(row["broken"])
        self.assertEqual(row["waiting_net"], 2000)
        fill["exit"] = "16"
        self.assertEqual(describe(day, trade, fill), {})

    def test_high_at_recovery_qualifies_but_equal_prior_peak_does_not(self):
        for high in (200, 201):
            row = path(np.array([200, 150, high, 120]), 1, 180)
            self.assertEqual(row["new_high"], high > 200)
            self.assertTrue(accepted(row, "retest"))
