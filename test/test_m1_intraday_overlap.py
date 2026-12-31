import unittest

import numpy as np

from strategies.m1_execution import order
from strategies.m1_intraday_overlap import Overlap, describe, extremes, first_breach, shared, watch
from strategies.m1_intraday_vacancy import priority
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


class SharedRangeTest(unittest.TestCase):
    def test_frozen_range_uses_only_interior_closes(self):
        route = dict(depart=0, touch=3, back=5, reclaim=8)
        prices = np.array([900, 800, 300, 0, -140, 0, 200, 500, 900, 1200])
        band = shared(prices, route)
        self.assertEqual((band["floor"], band["roof"], band["shape"]), (300, 500, "range"))
        self.assertEqual(band, shared(prices[:9], route))
        shifted = shared(prices*3+5000, route)
        self.assertEqual((shifted["floor"], shifted["roof"]), (5900, 6500))

    def test_distinguishes_point_disjoint_and_missing(self):
        prices = np.array([10, 4, 0, 0, 4, 10])
        r = dict(depart=0, touch=2, back=3, reclaim=5)
        self.assertEqual(shared(prices, r)["shape"], "point")
        prices[4] = 5
        self.assertEqual(shared(prices, r)["shape"], "apart")
        self.assertIsNone(shared(prices, dict(r, touch=1)))

    def test_wicks_only_use_the_original_fall_and_low_not_future_quotes(self):
        d = day_with([100, 500, 700, 440, 280, 170, 260, 580, 620, 1400])
        d.q.high[1] = 321000
        d.q.low[5] = 320040
        d.q.high[0] = 322000
        d.q.low[8] = 319800
        row = dict(upper=320300, peak=2, touch=4, back=6, j=8)
        self.assertEqual(extremes(d, row), dict(high=321000, low=320040))
        self.assertEqual(extremes(d, row), extremes(prefix(d, 9), row))


class RetestTest(unittest.TestCase):
    row = dict(j=1, high=320900, low=319900)
    band = dict(floor=320200, roof=320400)

    def observe(self, d):
        return watch(d, self.row, self.band)

    def test_wait_does_not_move_back_the_entry_time(self):
        d = day_with([0, 600, 550, 350, 240, 510, 970])
        self.assertNotIn("touch", self.observe(prefix(d, 3)))
        touched = self.observe(prefix(d, 4))
        self.assertEqual(touched["touch"], 4)
        self.assertNotIn("resume", touched)
        w = self.observe(d)
        self.assertEqual((w["test"], w["touch"], w["resume"], w["either"]), (3, 4, 6, 6))
        self.assertEqual(self.observe(prefix(d, 6))["resume"], 6)

    def test_wick_is_allowed_but_a_close_through_cancels(self):
        d = day_with([0, 600, 430, 860])
        d.q.low[2] = 320120
        w = self.observe(d)
        self.assertEqual((w["touch"], w["resume"]), (3, 3))
        d.q.close[2] = 320140
        w = self.observe(d)
        self.assertEqual(w["status"], "broken")
        self.assertNotIn("touch", w)
        self.assertNotIn("either", w)

    def test_inside_close_survives_until_breach_not_next_recovery(self):
        d = day_with([0, 600, 400, 200, 170, 760])
        w = self.observe(d)
        self.assertEqual((w["touch"], w["end"], w["status"]), (3, 4, "broken"))
        self.assertNotIn("resume", w)
        self.assertNotIn("either", w)

    def test_high_must_close_beyond_and_cannot_coincide_with_retest(self):
        d = day_with([0, 600, 930, 700])
        w = self.observe(d)
        self.assertEqual((w["escape"], w["either"]), (3, 3))
        self.assertNotIn("touch", w)
        d.q.low[2] = 320300
        w = self.observe(d)
        self.assertTrue(w["same_bar"])
        self.assertNotIn("either", w)
        d.q.low[2] = 319800
        self.assertEqual(self.observe(d)["status"], "both")
        d.q.low[2] = 320890
        d.q.close[2] = 320900
        self.assertNotIn("escape", self.observe(d))

    def test_high_after_contact_expires_without_a_second_signal(self):
        d = day_with([0, 600, 350, 960])
        w = self.observe(d)
        self.assertEqual(w["touch"], 3)
        self.assertNotIn("escape", w)
        self.assertNotIn("resume", w)

    def test_wider_wick_boundary_allows_a_later_retest(self):
        d = day_with([0, 600, 910, 330, 490])
        self.assertEqual(self.observe(d)["status"], "high")
        w = watch(d, dict(self.row, high=321000), self.band)
        self.assertEqual((w["test"], w["resume"]), (3, 5))

    def test_missing_minute_before_or_after_contact_prevents_fill(self):
        for k in (2, 3):
            d = day_with([0, 600, 350, 500])
            d.times[k:] += 1
            w = self.observe(d)
            self.assertEqual(w["status"], "gap")
            self.assertNotIn("touch", w)
        d = day_with([0, 600, 920, 500])
        d.times[3:] += 1
        self.assertNotIn("escape", self.observe(d))

    def test_no_entry_at_cutoff_or_skipped_range(self):
        d = day_with([0, 600, 350, 500], n=4)
        w = self.observe(d)
        self.assertEqual(w["status"], "cutoff")
        self.assertNotIn("touch", w)
        self.assertEqual(self.observe(day_with([0, 600, 100, 340]))["status"], "skipped")
        self.assertEqual(self.observe(day_with([0, 600, -200, 340]))["status"], "low")

    def test_empty_denominator_and_missing_leg_remain_in_summary(self):
        summary = describe([dict(kind="gap"), dict(kind="step_leap")])
        self.assertEqual((summary["n"], summary["shapes"]["incomplete"]), (2, 1))
        self.assertIsNone(summary["median_width"])


class InvalidationTest(unittest.TestCase):
    def test_newly_flat_order_is_reconsidered_with_same_initial_stop(self):
        d = day_with([0, 500, 530, 500, 300, 240, 225, 250])
        base = (order(d, 310, -1),)
        info = {d.q.stamps[2]: {"shared": {"floor": 320300}},
                d.q.stamps[7]: {"shared": {"floor": 319900}}}
        original, _ = priority(d, base, [2, 7], True)
        planner = Overlap.__new__(Overlap)
        paths, _ = planner.schedule(d, base, "invalidate", [2, 7], info)
        self.assertEqual(paths[0][:4], original[0][:4])
        self.assertEqual(paths[0][4:6], (6, 320225))
        self.assertEqual([t[0] for t in paths], [2, 7, 311])
        self.assertEqual([t[0] for t in original], [2, 311])

    def test_gap_invalidates_pending_exit_and_stop_is_checked_first(self):
        d = day_with([0, 500, 510, 250, 440, 260])
        d.times[4:] += 1
        self.assertEqual(first_breach(d, 2, 320300, 6), 6)
        d.q.low[3] = 318000
        base = (order(d, 310, -1),)
        info = {d.q.stamps[2]: {"shared": {"floor": 320300}}}
        planner = Overlap.__new__(Overlap)
        paths, _ = planner.schedule(d, base, "invalidate", [2], info)
        self.assertEqual(paths[0][4:6], (3, paths[0][3]))
        self.assertEqual(paths[1][:6], base[0][:6])
