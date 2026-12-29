import unittest
from collections import deque

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_execution import order
from strategies.m1_setup import next_signal, extend, take_profit, permitted, impulse, Morning


def tape():
    p = np.full(120, 200000)
    p[0] = 205000
    p[16] = 199900
    p[18:23] = 200100
    p[23:43] = 201300
    p[43:48] = 201400
    p[48:] = 202700
    q = QuoteBlock(np.arange(120), p.copy(), p+10, p-10, p.copy(), np.full(120, 20))
    return Day("2020-01-02", q, np.arange(360, 480), 119, 119)


class ManyTradesTests(unittest.TestCase):
    def test_first_break_and_first_break_toward_open_differ(self):
        day = tape()
        self.assertEqual(next_signal(day, 0, 15, "all"), (17, -1))
        self.assertIsNone(next_signal(day, 0, 15, "toward"))
        self.assertEqual(next_signal(day, 0, 15, "bank"), (19, 1))
        self.assertEqual(next_signal(prefix(day, 19), 0, 15, "bank"), (19, 1))
        self.assertIsNone(next_signal(prefix(day, 18), 0, 15, "bank"))
        day.times[17:] += 1
        self.assertIsNone(next_signal(day, 0, 15, "bank"))

    def test_profit_reopens_only_after_a_new_box(self):
        day = tape()
        # Only the exit index of the second position is used by extend.
        prior = (None, (None, None, None, None, 0))
        trades = extend(day, prior, "winners")
        self.assertEqual([(t[0], t[4]) for t in trades[2:]], [(19, 24), (44, 49)])
        self.assertEqual(take_profit(prefix(day, 24), 19, 1, trades[2][2], 24, "bank"), 24)
        self.assertIsNone(take_profit(day, 19, 1, trades[2][2], 23, "bank"))
        day.q.low[21] = 198000
        self.assertEqual(len(extend(day, prior, "winners")), 3)

    def test_symmetric_short_profit_and_no_trades_across_missing_minute(self):
        day = tape()
        q = day.q
        short = day._replace(q=q._replace(op=400000-q.op, high=400000-q.low,
                                           low=400000-q.high, close=400000-q.close))
        self.assertEqual(next_signal(short, 0, 15, "bank"), (19, -1))
        self.assertEqual(take_profit(short, 19, -1, 199890, 60, "bank"), 24)
        short.times[24:] += 1
        self.assertNotEqual(take_profit(short, 19, -1, 199890, 60, "bank"), 24)

    def test_morning_impulse_observes_only_completed_minutes(self):
        day = tape()._replace(times=np.arange(60, 180))
        self.assertIsNone(impulse(day, None))
        self.assertEqual(impulse(day, 200000), (24, 1))
        self.assertIsNone(impulse(prefix(day, 23), 200000))
        self.assertEqual(impulse(prefix(day, 24), 200000), (24, 1))
        day.times[24:] += 1
        self.assertEqual(impulse(day, 200000), (25, 1))

    def test_morning_gate_ignores_today_and_the_largest_winner(self):
        history = deque([100, -10], maxlen=3)
        self.assertFalse(permitted(history, False))
        history.append(-10)
        self.assertTrue(permitted(history, False))
        self.assertFalse(permitted(history, True))
        day = tape()._replace(times=np.arange(260, 380))
        pair = (order(day, 100, 1), None)
        rule = Morning(3)
        rule.previous = 200000
        rule.history = history
        plans = rule(day, pair)
        self.assertIs(plans["trimmed"], pair)
        self.assertIs(plans["combined"], pair)
        self.assertIs(plans["simplified"][0], plans["recent"][0])
        self.assertEqual(plans["recent"][0][4], 85)
        self.assertIs(plans["recent"][1], pair[0])
        self.assertGreater(rule.history[-1], 0)
        self.assertEqual(rule.previous, 202700)

    def test_no_backfill_when_early_exit_overlaps_original_entry(self):
        day = tape()._replace(times=np.arange(260, 380))
        pair = (order(day, 85, 1), None)
        rule = Morning(3)
        rule.previous = 200000
        rule.history.extend([10, 10, 10])
        plans = rule(day, pair)
        self.assertEqual(len(plans["combined"]), 1)
        self.assertIs(plans["simplified"], plans["combined"])
        self.assertIs(plans["base"], pair)
