import unittest

import numpy as np

from strategies.m1_level_revisit import Level
from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_staged_basis import exposed, follow, lot, make_basis, value
from strategies.m1_staged_paths import category, freeze, inspect, prices, reaction


def session(values, day=1):
    date = f"2024-07-{day:02}"
    stamps = [f"{date}T08:{i:02}:00+00:00" for i in range(len(values))]
    close = 200000+np.array(values)
    q = QuoteBlock(stamps, close.copy(), close+10, close-10, close, np.full(len(close), 20))
    return Day(date, q, np.arange(480, 480+len(close)), len(close)-1, stamps[-1])


def line(day, price, side=1):
    return Level(day.date, "pivot", day.q.stamps[1], side, 200000+price, 100)


def two_days():
    a = session([-200, 0, 0, 150])
    b = session([120, 400, 401, 450], 2)
    return make_basis(a, b, lot(a, line(a, -150)), lot(b, line(b, 200)))


class StagedBasisTest(unittest.TestCase):
    def test_next_open_and_previous_spread_no_future_entry(self):
        a = session([0, 10, 35, 55])
        a.q.spread[1:3] = [37, 89]
        self.assertEqual(lot(a, line(a, -150))["paid"], 200092)
        self.assertEqual(lot(a, line(a, 200, -1))["paid"], -200015)
        a.times[2:] += 2
        self.assertIsNone(lot(a, line(a, -150)))
        self.assertIsNone(lot(session([0, 10, 35]), line(a, -150)))

    def test_odd_cent_preserved_and_short_exit_moves_with_spread(self):
        r = two_days()
        self.assertEqual(prices(r, 20)["combined"], 400521)
        self.assertEqual(prices(r, 97)["combined"], 400521)
        self.assertEqual(r["day2"], "intact")
        a = session([200, 0, 0, -150])
        b = session([-120, -400, -401, -450], 2)
        short = make_basis(a, b, lot(a, line(a, 150, -1)), lot(b, line(b, -200, -1)))
        self.assertEqual(prices(short, 20)["combined"], 399479)
        self.assertEqual(prices(short, 40)["combined"], 399439)
        self.assertEqual(value(199940, 20, -1), short["one"]["paid"])

    def test_lost_first_level_and_prior_cost_revisit_are_different(self):
        a, b = session([-200, 0, 0, 150]), session([120, 400, 401, 250, 450], 2)
        one, two = lot(a, line(a, -150)), lot(b, line(b, 200))
        self.assertEqual(make_basis(a, b, one, two)["day2"], "revisited")
        b.q.close[0] = 199850
        self.assertEqual(make_basis(a, b, one, two), "old_level_touched")
        b.q.close[0] = 200120
        b.q.op[2] = 200060
        self.assertEqual(make_basis(a, b, one, lot(b, line(b, -60))), "first_not_profitable")

    def test_crossing_outcomes_do_not_change_frozen_pair(self):
        rows = []
        for i in (3, 4):
            r = two_days()
            a = session([400, 261, 260, 300, 500, 0], i)
            self.assertTrue(follow(a, r, [], 1))
            self.assertEqual(category(r), "continuous")
            self.assertEqual(r["contacts"]["combined"]["bar"], 2)
            self.assertEqual(inspect(a, r)["status"], "second")
            rows.append(r)
        fixed = freeze(rows)
        self.assertEqual(fixed[0]["ids"], [0, 1])
        a.q.close[4] = 199990
        self.assertEqual(inspect(a, rows[1])["status"], "first")
        a.times[4:] += 2
        self.assertEqual(inspect(a, rows[1])["status"], "gap")
        self.assertEqual(freeze(rows), fixed)

    def test_opening_and_late_contact_never_replaced_by_later_touch(self):
        for seq, reason in (([250, 310, 240, 100], "opening"), ([300, 400, 250], "late")):
            r = two_days()
            self.assertTrue(follow(session(seq, 3), r, [], 1))
            self.assertTrue(follow(session([400, 250, 100], 4), r, [], 2))
            self.assertEqual(category(r), reason)
        r = two_days()
        self.assertTrue(follow(session([400, 250, 100], 5), r, [], 5))
        self.assertEqual(category(r), "older")

    def test_reaction_known_only_after_reversal_and_position_at_close(self):
        a = session([100, 50, 170, 210, 140, 300])
        v = prefix(a, 4)
        self.assertIsNone(reaction(v.q.close, v.q.spread, 1))
        self.assertEqual(reaction(a.q.close, a.q.spread, 1),
                         dict(low=1, up=2, high=3, confirmed=4))
        t = dict(entry=a.q.stamps[1], exit=a.q.stamps[4], side=-1)
        self.assertEqual(exposed([t], a.q.stamps[1], 1), "opposed")
        self.assertEqual(exposed([t], a.q.stamps[3], -1), "aligned")
        self.assertEqual(exposed([t], a.q.stamps[4], -1), "flat")


if __name__ == "__main__":
    unittest.main()
