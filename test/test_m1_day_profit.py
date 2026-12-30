import unittest
from datetime import datetime, timedelta

import numpy as np

from strategies.m1_account_risk import INITIAL
from strategies.m1_accounts import TARGET, Trace, timed_fill
from strategies.m1_day_profit import manage, share
from strategies.m1_execution import net
from strategies.m1_market import Day, QuoteBlock


def order(marks, start=1, side=1, final=500):
    end = start+len(marks)
    market = np.full(end+1, 10000+side*100)
    return start, side, 10000, 10000-side*900, end, 10000+side*final, market, np.array(marks)


class DayProfitTest(unittest.TestCase):
    def test_trace_prices_micro_days_without_a_hard_stop(self):
        stamps = [f"2026-02-03T06:1{i}:00+00:00" for i in range(5)]
        c = np.full(5, 200000)
        q = QuoteBlock(stamps, c, c+10, c-10, c, np.full(5, 20))
        day = Day("2026-02-03", q, np.arange(370, 375), 4, stamps[-1])
        loc = {s: i for i, s in enumerate(stamps)}
        for side in (1, -1):
            t = timed_fill(day, 1, side)
            t.update(balance=INITIAL+t["pnl"], stop=None)
            v = Trace((stamps[0], stamps[-1]))
            self.assertTrue(v.add(day, loc, t))
            self.assertEqual((v.day_loss, v.minimum), (60, INITIAL-60))

    def test_calendar_has_no_future_quote_filter(self):
        monday = datetime(2026, 1, 5)
        due = monday+timedelta(days=14)
        self.assertEqual(share(monday, due, INITIAL), 100000)
        self.assertEqual(share(monday+timedelta(days=7), due, INITIAL-1), 200001)
        self.assertEqual(share(monday+timedelta(days=11), due, TARGET-201), 201)

    def test_ignore_every_profitable_swing(self):
        for s in (1, -1):
            seq = (order([100, 1000, 200, 1500, 1, 5000], side=s),)
            self.assertEqual(manage(seq, INITIAL, 1000, "room"), (seq, None))
            bank, info = manage(seq, INITIAL, 1000, "bank")
            self.assertEqual((bank[0][4], info["decision"], net(bank[0])), (3, 2, 1400))

    def test_lost_daily_gain_after_reaching_share(self):
        seq = (order([-20, 900, -40, 1500, 300, 0, 5000]), order([10], start=20))
        out, info = manage(seq, INITIAL, 1000, "room")
        self.assertEqual((len(out), out[0][4], info["trigger"], info["decision"]), (1, 7, 4, 6))

    def test_earlier_loss_must_be_recovered(self):
        seq = (order([-100], final=-20), order([1100, 2000, 1800], start=4))
        self.assertEqual(net(seq[0]), -1000)
        out, info = manage(seq, INITIAL, 1000, "bank")
        self.assertEqual((info["trigger"], out[-1][4]), (5, 6))

    def test_account_target_preempts_new_exit(self):
        seq = (order([150, 990, 2000, -10, 200]),)
        self.assertEqual(manage(seq, TARGET-2000, 1000, "room"), (seq, None))

    def test_settled_early_gain_prevents_later_orders(self):
        seq = (order([100, 500], final=90), order([2000], start=5))
        for m in ("bank", "room"):
            out, info = manage(seq, INITIAL, 1000, m)
            self.assertEqual(out, seq[:1])
            self.assertTrue(info["settled"])

    def test_exit_at_open_precedes_intrabar_stop(self):
        tr = order([1300, 100, -100], final=-900)
        out, info = manage((tr,), INITIAL, 1000, "room")
        self.assertEqual((info["decision"], out[0][4], net(out[0])), (3, 4, 1400))
