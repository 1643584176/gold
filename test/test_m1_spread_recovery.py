import unittest
from datetime import datetime, timedelta

from strategies.m1_execution import cut, order
from strategies.m1_market import prefix, session
from strategies.m1_recover31 import Audit
from strategies.m1_spread_recovery import MODES, alternatives, detect


def sample(missing=None):
    start = datetime.fromisoformat("2026-12-22T04:30:00+00:00")
    day = session([[(start+timedelta(minutes=i)).isoformat(), 2000, 2001, 1999,
                    2000, 1, 40 if i == 30 else 0] for i in range(120) if i != missing])
    day.q.close[31] += 1
    return day._replace(cutoff=len(day.times)-1)


def plan(day, early=None):
    main = (order(day, 95, 1),)
    return (cut(order(day, early, 1), 70), *main) if early else main


class SpreadRecoveryTest(unittest.TestCase):
    def test_median_and_midpoint_keep_half_cents(self):
        day = sample()
        day.q.spread[15:30] = 21
        self.assertIsNone(detect(day))
        day.q.spread[30:33] = [41, 21, 21]
        self.assertEqual(detect(day), (30, 41, 33, -1, None))
        self.assertEqual(detect(prefix(day, 34)), detect(day))
        self.assertEqual(detect(prefix(day, 33))[-1], "unrecovered")
        self.assertEqual(alternatives(day, plan(day), {}, MODES)["follow"][0][:2], (34, -1))

    def test_first_spike_only_and_continuity(self):
        self.assertIsNone(detect(sample(missing=2)))
        day = sample(missing=31)
        day.q.spread[33] = 55
        self.assertEqual(detect(day)[-1], "gap")
        day = sample()
        day.q.spread[30:45] = 40
        self.assertEqual(detect(day)[-1], "unrecovered")
        day.q.spread[30:46] = 20
        day.q.spread[45] = 40
        self.assertIsNone(detect(day))

    def test_flat_or_original_first(self):
        day = sample()
        for early in (31, 32):
            base = plan(day, early)
            self.assertIs(alternatives(day, base, {}, MODES)["fade"], base)
        day.q.close[31] -= 1
        day.q.spread[35] = 45
        day.q.close[36] += 1
        info = {}
        base = plan(day)
        self.assertIs(alternatives(day, base, info, MODES)["follow"], base)
        self.assertEqual(info["skip"], "flat")

    def test_add_or_replace_and_actual_account_fills(self):
        day = sample(missing=32)
        for early in (None, 33):
            base, info = plan(day, early), {}
            plans = alternatives(day, base, info, MODES)
            self.assertIs(plans["base"], base)
            self.assertEqual(info["gap"], 1)
            self.assertEqual(info["replaced"], day.q.stamps[early] if early else None)
            for mode, side in (("follow", 1), ("fade", -1)):
                first, regular = plans[mode]
                self.assertEqual(first[:2], (32, side))
                self.assertEqual(day.times[first[4]], 345)
                self.assertIs(regular, base[-1])
                audit = Audit(day.date)
                self.assertTrue(audit.step(day, base, plans[mode], info["entry"]))
                fill = audit.fills[day.date]
                self.assertEqual((fill["side"], fill["pnl"]), (side, info[mode]["net"]))

    def test_stop_before_exit_and_cutoff_priority(self):
        day = sample()
        base = plan(day)
        day.q.low[35] = day.q.low[75] = 198000
        self.assertEqual(alternatives(day, base, {}, MODES)["follow"][0][4], 35)
        day.q.low[35] = 199900
        trade = alternatives(day, base, {}, MODES)["follow"][0]
        self.assertEqual(trade[4:6], (75, 200000))
        short = day._replace(cutoff=32)
        self.assertIs(alternatives(short, base, {}, MODES)["fade"], base)
