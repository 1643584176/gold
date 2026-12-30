import unittest

import numpy as np

from strategies.m1_accounts import INITIAL, TARGET
from strategies.m1_direction_audit import check_fill, panel
from strategies.m1_direction_choice import choose, features, forecast, structure
from strategies.m1_execution import costlier, cut, order
from strategies.m1_market import prefix, session


def sample(prices):
    rows = [[f"2024-06-03T06:{i:02}:00+00:00", p, p, p, p, 1, 30]
            for i, p in enumerate(prices)]
    return session(rows)._replace(cutoff=len(rows)-1)


class ChoiceTest(unittest.TestCase):
    def test_confirmed_break_return_and_gap_reset(self):
        for side in (1, -1):
            path = side*np.array([0, 15, 5, 15, 19, 15])
            times = np.arange(len(path))
            self.assertEqual(structure(times[:4], path[:4], 10, side)["breakout"], 0)
            before = structure(times[:5], path[:5], 10, side)
            self.assertEqual((before["leg"], before["breakout"]), (1, 1))
            self.assertGreater(before["margin"], 0)
            self.assertEqual(structure(times, path, 10, side)["breakout"], -1)
            times[4:] += 5
            self.assertEqual(structure(times, path, 10, side), dict(leg=0, breakout=0, margin=0))

    def test_entry_bar_cannot_change_inputs(self):
        day = sample([2000, 2001, 2000, 2002, 1900, 1800])
        prior = {60: [200100]*20, 240: [200300]*20}
        args = 4, 1, prior, [800]*20
        state = features(prefix(day, 4), *args)
        self.assertEqual((state["h1"], state["h4"]), (1, -1))
        self.assertEqual(features(day, *args), state)

    def test_no_label_from_current_year_and_no_switch_at_zero(self):
        rows = [dict(date=d, delta=y, features=dict(scale=1., previous=0., used=0.))
                for d, y in [("2017-01", 0), ("2018-01", 10), ("2018-12", 10), ("2019-03", -50)]]
        fits = forecast(rows, "range")
        self.assertIsNone(rows[0]["predicted"])
        self.assertEqual([r["switch"] for r in rows], [False, False, False, True])
        self.assertEqual(fits["2019"]["last"], "2018-12")
        rows[1]["delta"] = -999
        forecast(rows, "range")
        self.assertEqual([r["switch"] for r in rows], [False]*4)

    def test_stressed_choice_preserves_early_order_and_prices_both_sides(self):
        day = sample([2000]*7)
        for side in (1, -1):
            early = cut(order(day, 1, side), 2)
            base = tuple(costlier(t, 40) for t in (early, order(day, 3, side)))
            other = early, order(day, 3, -side)
            self.assertIs(choose(day, base, other, False), base)
            changed = choose(day, base, other, True)
            self.assertEqual(changed[0][:6], base[0][:6])
            self.assertEqual(changed[1][2], other[1][2]-40*side)
            np.testing.assert_array_equal(changed[1][7], other[1][7]-800)

    def test_repricing_honors_open_gap_and_prior_target(self):
        day = sample([2000, 2000, 1980, 1985])
        stamps = day.q.stamps
        indices = {s: i for i, s in enumerate(stamps)}
        fill = dict(entry=stamps[1], exit=stamps[2], price=200040, side=1, stop=199000,
                    fill=197990, pnl=-41400, balance=INITIAL-41400)
        self.assertTrue(check_fill(day, indices, fill))
        fill["fill"] = 198990
        self.assertFalse(check_fill(day, indices, fill))
        day.q.close[1] = day.q.high[1] = 200200
        day.q.op[2] = day.q.high[2] = 200300
        fill.update(fill=200290, pnl=4600, balance=TARGET+3600)
        self.assertTrue(check_fill(day, indices, fill))

    def test_rank_uses_within_year_pairs_and_excludes_equal_payoffs(self):
        rows = [dict(date=d, delta=y, predicted=p, mean=0, switch=False, actual_delta=0,
                     first_delta=-y)
                for d, y, p in [("2020-01", 10, -1), ("2020-02", -5, -2), ("2020-03", 0, -3),
                                ("2021-01", 5, -5), ("2021-03", -2, -5)]]
        report = panel(rows)
        self.assertEqual(report["ranking"]["auc"], .75)
        self.assertEqual(report["ties"], 1)
        self.assertEqual((report["gained_lead"], report["lost_lead"]), (2, 2))
