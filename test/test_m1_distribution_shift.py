import unittest
from datetime import datetime, timedelta

from strategies.m1_distribution_shift import MODES, Distribution, band, flipped, shift
from strategies.m1_execution import cut, diagnostic, order
from strategies.m1_market import session
from strategies.m1_recover31 import Audit


def sample(date="2026-12-22", price=2000):
    start = datetime.fromisoformat(date+"T05:55:00+00:00")
    rows = [[(start+timedelta(minutes=i)).isoformat(), price, price+1, price-1, price, 1, 20]
            for i in range(130)]
    return session(rows)._replace(cutoff=129)


def planner():
    result = Distribution()
    result.history.extend([("2026-12-18", (197000, 198000)), ("2026-12-21", (199000, 200000))])
    return result


class DistributionTest(unittest.TestCase):
    def test_band_excludes_cutoff_and_uses_observed_ranks(self):
        day = sample()._replace(cutoff=6)
        day.q.close[:7] = [40, 10, 30, 50, 20, 60, 0]
        self.assertEqual(band(day), (20, 40))

    def test_strict_separation_and_inclusive_open(self):
        a, b, c = ("a", (10, 20)), ("b", (20, 30)), ("c", (21, 32))
        self.assertEqual(shift([a], 15), 0)
        self.assertEqual(shift([a, b], 25), 0)
        self.assertEqual(shift([a, c], 21), 1)
        self.assertEqual(shift([c, a], 20), -1)
        self.assertEqual(shift([c, a], 21), 0)

    def test_history_advances_after_consumption_and_resets_between_periods(self):
        days = [sample("2026-12-21", 1980), sample()]
        refs = [{"base": [list(t) for t in diagnostic(day, (order(day, 10, 1),))]} for day in days]
        p = Distribution()
        stream = p.records(zip(days, refs))
        next(stream)
        self.assertFalse(p.history)
        next(stream)
        self.assertEqual(list(p.history), [(days[0].date, (198000, 198000))])
        self.assertEqual(list(stream), [])
        self.assertEqual(len(p.history), 2)
        self.assertFalse(Distribution().history)

    def test_aligned_signal_preserves_exact_plan_and_flip_preserves_early_trade(self):
        day = sample()
        early = cut(order(day, 1, 1), 3)
        for side, changed in ((1, "fade"), (-1, "follow")):
            base = (early, order(day, 10, side))
            info = {}
            plans = planner()(day, base, info, MODES)
            self.assertEqual(info["changed"], changed)
            self.assertIs(plans["base"], base)
            self.assertIs(plans["follow" if changed == "fade" else "fade"], base)
            self.assertIs(plans[changed][0], early)
            self.assertEqual(plans[changed][1][:2], (10, -side))
            audit = Audit(day.date)
            self.assertTrue(audit.step(day, base, plans[changed], info["entry"]))
            self.assertEqual(audit.fills[day.date]["side"], -side)

    def test_new_stop_rebuilds_second_and_third_and_removes_stale_signals(self):
        day = sample()
        day.q.low[12] = 198000
        day.q.close[43] = day.q.high[43] = 200200
        day.q.low[46] = 198000
        day.q.close[62] = day.q.high[62] = 200200
        day.q.op[0] = 200500
        base = (order(day, 10, -1),)
        seq = flipped(day, base, 0, False)
        self.assertEqual([t[0] for t in seq], [10, 44, 63])
        self.assertEqual(len(flipped(day, seq, 0, False)), 1)

    def test_delayed_reentry_uses_new_second_trade(self):
        day = sample()
        day.q.low[12] = 198000
        day.q.close[43] = day.q.high[43] = 200200
        day.q.close[45] = day.q.high[45] = 200400
        base = (order(day, 10, -1),)
        seq = flipped(day, base, 0, True)
        self.assertEqual([t[0] for t in seq], [10, 46])

    def test_first_direction_does_not_use_current_day_close_distribution(self):
        day = sample()
        p = planner()
        day.q.close[10:] = 198000
        info = {}
        p(day, (order(day, 10, -1),), info, MODES)
        self.assertEqual(info["direction"], 1)
        self.assertEqual(info["changed"], "follow")
