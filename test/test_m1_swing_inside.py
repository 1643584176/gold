import unittest
from datetime import datetime, timedelta

import numpy as np

from strategies.m1_market import session
from strategies.m1_swing_inside import diagnostics, groups, inside, observe, overlap, paired, predict
from strategies.m1_swing_streak import observe as streak_events


def sample(prices, gap=None):
    start = datetime.fromisoformat("2026-12-22T06:00:00+00:00")
    rows = []
    for i, price in enumerate(prices):
        stamp = start+timedelta(minutes=i+int(gap is not None and i >= gap))
        op = prices[max(i-1, 0)]
        rows.append([stamp.isoformat(), op, max(op, price), min(op, price), price, 1, 20])
    return session(rows)


def rows_for(day):
    avg = [np.full(len(day.times), 200000), np.zeros(len(day.times))]
    return list(streak_events(day, avg, dict(band="normal"), 100))


class SwingInsideTest(unittest.TestCase):
    def test_mirror_exact_half_tie_and_strict_reclaim(self):
        for side in (-1, 1):
            path = 100+side*np.array([0, 6, 8, 3, 8, 9, 10])
            x = inside(path, side, 10)
            self.assertEqual((x["peak"], x["turn"], x["reclaim"]), (2, 3, 5))
            self.assertEqual((x["travel"], x["efficiency"]), (20, .5))
            self.assertEqual(x["kind"], "retest")

    def test_odd_unit_rounding_jump_and_first_crossing(self):
        self.assertIsNone(inside(np.array([]), 1, 11))
        self.assertEqual(inside(np.array([0, 6, 1, 11]), 1, 11)["kind"], "other")
        self.assertEqual(inside(np.array([0, 6, 0, 11]), 1, 11)["kind"], "retest")
        self.assertEqual(inside(np.array([0, 13]), 1, 11)["kind"], "jump")
        self.assertIsNone(inside(np.array([0, 11, 13]), 1, 11))
        self.assertIsNone(inside(np.array([0, -1, 11]), 1, 11))

    def test_first_not_replaced_by_resolved_event_after_gap(self):
        day = sample([100, 100.6, 100.1, 101, 100, 101, 105, 106], gap=4)
        frozen = rows_for(day)
        rows = observe(day, frozen)
        self.assertEqual([r["daily_first"] for r in rows], [True, False])
        self.assertEqual([r["kind"] for r in rows], ["retest", "jump"])
        self.assertEqual([r["end"] for r in rows], ["gap", "target"])
        self.assertEqual(groups(rows)["retest"]["known"], 0)
        self.assertEqual(groups(rows)["without"]["known"], 1)
        frozen[0]["large"] = True
        self.assertIsNone(observe(day, frozen))

    def test_same_efficiency_can_hide_different_reversal_sizes(self):
        for seq, expected in (([0, 7, 2, 10], "retest"), ([0, 4, 1, 7, 5, 10], "other")):
            info = inside(np.array(seq), 1, 10)
            self.assertEqual((info["kind"], info["efficiency"]), (expected, .5))

    def test_past_only_forecast_and_months_without_retest(self):
        day = sample([100, 101, 105, 104, 105, 104])
        rows = observe(day, rows_for(day))
        training = [dict(r, bar=r["bar"].replace("2026", "2019")) for r in rows]
        self.assertTrue(predict(training+rows))
        previous = [r["p"].copy() for r in rows]
        for r in rows:
            r["large"] = False
        self.assertTrue(predict(training+rows))
        self.assertEqual(previous, [r["p"] for r in rows])
        self.assertEqual(paired(rows)["rate_samples"], 0)
        self.assertEqual(overlap(rows)["exposed"], 0)
        summary = diagnostics(rows)
        self.assertEqual(summary["efficiency_fifths"][4]["n"], len(rows))
        self.assertEqual(summary["checks"]["multi_step"]["scores"]["n"], 0)

    def test_overlap_weights_controls_by_retest_counts_within_shared_cells(self):
        def event(side, kind, y):
            return dict(bar="2026-05", side=side, kind=kind, large=y, before=10, travel=20,
                        features=dict(h1=1, h4=-1))
        rows = [event(1, "retest", True), event(1, "retest", False),
                event(1, "other", True), event(-1, "retest", False)]
        self.assertEqual(overlap(rows), dict(cells=1, hits=1, exposed=2, controls=1, expected=2))
