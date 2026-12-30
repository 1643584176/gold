import unittest
from datetime import datetime, timedelta

from strategies.m1_execution import cut, order
from strategies.m1_market import prefix, session
from strategies.m1_prior_rejection import MODES, PriorRejection, first_touch
from strategies.m1_recover31 import Audit


def sample(date="2026-12-22", missing=None):
    start = datetime.fromisoformat(date+"T05:10:00+00:00")
    day = session([[(start+timedelta(minutes=i)).isoformat(), 2000, 2001, 1999, 2000, 1, 20]
                   for i in range(70) if i != missing])
    return day._replace(cutoff=len(day.times)-1)


def plan(day, early=None):
    main = (order(day, 55, 1),)
    return (cut(order(day, early, 1), 30), *main) if early else main


def warmed():
    previous = sample("2026-12-21")
    previous.q.high[-1] = 220000
    previous.q.low[-1] = 180000
    planner = PriorRejection()
    planner(previous, plan(previous), {}, MODES)
    return planner


class RejectionTest(unittest.TestCase):
    def test_low_rejection_previous_cutoff_and_closed_quotes_only(self):
        day = sample()
        day.q.low[1] = 199890
        day.q.close[1] = 199900
        day.q.high[2] = 202000
        base = plan(day)
        info = {}
        plans = warmed()(day, base, info, MODES)
        self.assertEqual(first_touch(prefix(day, 2), info["low"], info["high"]), (1, 1, "inside"))
        self.assertIs(plans["base"], base)
        self.assertEqual(plans["reject"][0][:2], (2, 1))
        self.assertEqual(day.times[plans["reject"][0][4]], 345)
        self.assertIs(plans["reject"][1], base[0])
        audit = Audit(day.date)
        self.assertTrue(audit.step(day, base, plans["reject"], info["entry"]))
        self.assertEqual(audit.executed, [info["entry"]])

    def test_outside_close_then_later_return_is_never_traded(self):
        day = sample()
        day.q.high[1] = day.q.close[1] = 200110
        day.q.low[2] = 199880
        base = plan(day)
        info = {}
        self.assertIs(warmed()(day, base, info, MODES)["reject"], base)
        self.assertEqual(info["skip"], "old_close_break")

    def test_open_outside_double_breach_and_late_bar(self):
        day = sample()
        day.q.high[0] = day.q.op[0] = 200110
        self.assertIsNone(first_touch(day, 199900, 200100))
        day.q.op[0] = 200000
        day.q.low[0] = 199890
        self.assertEqual(first_touch(day, 199900, 200100)[2], "both")
        day = sample()
        day.q.high[5] = 200110
        self.assertIsNone(first_touch(day, 199900, 200100))

    def test_existing_signal_wins_ties_but_later_early_trade_is_removed(self):
        day = sample()
        day.q.high[2] = 200110
        for k in (1, 3):
            base = plan(day, k)
            self.assertIs(warmed()(day, base, {}, MODES)["reject"], base)
        base = plan(day, 4)
        chosen = warmed()(day, base, {}, MODES)["reject"]
        self.assertEqual([t[:2] for t in chosen], [(3, -1), (55, 1)])
        self.assertIs(chosen[1], base[1])

    def test_gap_next_available_open_and_no_entry_at_liquidation(self):
        day = sample(missing=2)
        day.q.high[1] = 200110
        info = {}
        plans = warmed()(day, plan(day), info, MODES)
        self.assertEqual(day.times[plans["reject"][0][0]], 313)
        self.assertEqual(info["gap"], 1)
        base = plan(day)
        self.assertIs(warmed()(day._replace(cutoff=2), base, {}, MODES)["reject"], base)

    def test_reset_and_out_of_order_day(self):
        day = sample()
        base = plan(day)
        planner = PriorRejection()
        self.assertIs(planner(day, base, {}, MODES)["reject"], base)
        self.assertIsNone(planner(day, base, {}, MODES))
