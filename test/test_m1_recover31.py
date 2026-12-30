import unittest
from datetime import datetime, timedelta

from strategies.m1_execution import order
from strategies.m1_market import prefix, session
from strategies.m1_recover31 import MODES, Audit, alternatives, paired, signal


def sample(missing=None):
    start = datetime.fromisoformat("2026-12-22T19:30:00+00:00")
    day = session([[(start+timedelta(minutes=i)).isoformat(), 2000, 2001, 1999, 2000, 1, 20]
                   for i in range(121) if i != missing])
    day.q.low[3] = 198000
    return day


class RecoverTest(unittest.TestCase):
    def test_remove_best_five_differences_including_one_sided_dates(self):
        base = {"a": 500, "b": 30, "c": -5}
        candidate = {"a": 490, "c": -4, "d": 20, "e": 30, "f": 40, "g": 50}
        self.assertEqual(paired(base, candidate), dict(delta=101, ex_top5=-40, loss_days=1))

    def test_midpoint_is_strict_and_uses_closed_bars_only(self):
        day = sample()
        self.assertFalse(signal(day, 3, 1, 199000))
        day.q.close[33] = 200050
        day.q.high[34] = 205000
        self.assertTrue(signal(prefix(day, 34), 3, 1, 200050))
        self.assertTrue(signal(day, 3, 1, 200050))
        self.assertFalse(signal(day, 3, 1, 200051))

    def test_short_uses_ask_for_recovery(self):
        day = sample()
        day.q.close[33] = 199950
        day.q.spread[33] = 60
        self.assertTrue(signal(day, 3, -1, 200010))
        self.assertFalse(signal(day, 3, -1, 200009))

    def test_gap_or_cutoff_does_not_advance_entry(self):
        for missing in (5, 33, 34):
            self.assertIsNone(signal(sample(missing), 3, 1, 199000))
        self.assertIsNone(signal(sample()._replace(cutoff=34), 3, 1, 199000))

    def test_no_recovery_keeps_existing_second(self):
        day = sample()
        base = (order(day, 1, 1), order(day, 70, 1))
        plans = alternatives(day, base, {}, MODES)
        self.assertIs(plans["recover"], base)
        self.assertEqual(plans["always"][1][0], 34)
        self.assertEqual(len(plans["skip"]), 1)

    def test_new_stop_rebuilds_third_and_trades_in_account(self):
        day = sample()
        day.q.op[0] = 200500
        day.q.close[33] = 200050
        day.q.low[40] = 198000
        day.q.close[56] = day.q.high[56] = 200200
        base = (order(day, 1, 1), order(day, 70, 1))
        info = {}
        plans = alternatives(day, base, info, MODES)
        self.assertEqual([t[0] for t in plans["recover"]], [1, 34, 57])
        audit = Audit(day.date)
        self.assertTrue(audit.step(day, base, plans["recover"], info["entry"]))
        self.assertEqual(audit.executed, [day.q.stamps[34]])

    def test_prague_midnight_resets_loss_reference_on_gap(self):
        day = sample()
        day.q.stamps[-1] = day.date+"T23:03:00+00:00"
        day.times[-1] = 1383
        first = order(day, 1, 1)
        second = order(day, 34, 1)
        audit = Audit(day.date)
        self.assertTrue(audit.step(day, (first, second), (first, second), None))
        self.assertEqual(audit.crossings, [(day.q.stamps[-2], day.q.stamps[-1])])
        self.assertEqual(audit.gaps, 1)
