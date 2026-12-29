import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_execution import order
from strategies.m1_reversal_response import alternatives, first_drop, reentry


def sample():
    date = "2025-02-03"
    t = np.arange(320, 370)
    stamps = [date+f"T{m//60:02d}:{m%60:02d}:00+00:00" for m in t]
    p = np.full(len(t), 200000)
    q = QuoteBlock(stamps, p.copy(), p+15, p-15, p.copy(), np.full(len(p), 20))
    return Day(date, q, t, len(t)-1, stamps[-1])


class ResponseTest(unittest.TestCase):
    def setUp(self):
        self.day = sample()
        self.q = self.day.q
        self.q.close[:7] = [199700, 199200, 198990, 198900, 199150, 199025, 199160]
        self.base = (order(self.day, 41, 1),)

    def test_retry_ignores_the_exit_bar_and_executes_next_open(self):
        self.q.close[3:7] = [197400, 197900, 198149, 198150]
        self.assertEqual(reentry(self.day, 3, 3), 7)
        self.assertEqual(reentry(prefix(self.day, 7), 3, 3), 7)
        self.day.times[6:] += 1
        self.assertIsNone(reentry(self.day, 3, 3))

    def test_virtual_stop_never_charges_a_first_trade(self):
        self.q.low[3] = 197000
        self.q.close[4:7] = [197900, 198149, 198150]
        plans = alternatives(self.day, self.base, {}, ("early", "stop_bounce", "paper_bounce"))
        self.assertEqual([t[0] for t in plans["stop_bounce"]], [3, 7, 41])
        self.assertEqual([t[0] for t in plans["paper_bounce"]], [7, 41])
        self.assertEqual(plans["stop_bounce"][1][4], 25)
        self.assertEqual(plans["paper_bounce"][0][:6], plans["stop_bounce"][1][:6])

    def test_original_order_has_priority_when_paper_stop_is_pending(self):
        self.q.low[4] = 197000
        base = (order(self.day, 4, 1), *self.base)
        seq = alternatives(self.day, base, {}, ("paper_bounce",))["paper_bounce"]
        self.assertIs(seq, base)

    def test_no_retry_after_deadline_or_while_first_order_survives(self):
        self.assertIsNone(reentry(self.day, 3, 24))
        plans = alternatives(self.day, self.base, {}, ("stop_bounce", "paper_bounce"))
        self.assertEqual([t[0] for t in plans["stop_bounce"]], [3, 41])
        self.assertIs(plans["paper_bounce"], self.base)

    def test_first_break_must_be_downward_and_on_a_closed_bar(self):
        self.assertEqual(first_drop(prefix(self.day, 3)), 3)
        self.q.close[0] = 201001
        self.assertIsNone(first_drop(self.day))
