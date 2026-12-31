import unittest

from strategies.m1_layer_clearance import classify, location, select
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


class ClearanceTest(unittest.TestCase):
    def test_outer_edges_in_real_quote_coordinates(self):
        band = dict(lower=101, upper=201)
        self.assertEqual(location(101, -1, band), "inside")
        self.assertEqual(location(100, -1, band), "clear")
        self.assertEqual(location(100, 1, band), "opposed")
        self.assertEqual(location(200, 1, band), "inside")
        self.assertEqual(location(201, 1, band), "clear")
        self.assertEqual(location(201, -1, band), "opposed")
        self.assertEqual(location(101, -1, None), "missing")

    def test_wait_starts_at_arming_close_and_excludes_confirmation(self):
        day = day_with([0, 0, 0, 1000, 1000, 900, 1900, -2100])
        data = classify(day, 4, 6, 1)
        self.assertEqual((data["live"], data["wait"]), ("clear", "inside"))
        self.assertEqual(data, classify(prefix(day, 6), 4, 6, 1))
        self.assertEqual(classify(day, 5, 6, 1)["wait"], "missing")
        day.q.close[6:] = 100
        self.assertEqual(data, classify(day, 4, 6, 1))
        day.times[6:] += 1
        self.assertIsNone(classify(day, 4, 6, 1))

    def test_single_decision_no_later_chase(self):
        day = day_with([0, 0, 0, 1000, 1000, 900, 1900])
        arm, at = day.q.stamps[4], day.q.stamps[6]
        old = {arm: dict(k=4, resolution=at, status="agree", side=1)}
        new = dict(events={"tests": {}}, plans={"both": {"eligible": [at]}})
        orders, events = select(day, old, new)
        self.assertEqual(orders, dict(both={6: 1}, live={6: 1}, wait={}))
        self.assertEqual(list(events), [at])
        new["events"]["tests"][arm] = dict(k=4, entry=at, shift="down", status="agree")
        new["plans"]["both"]["eligible"] = []
        self.assertEqual(select(day, old, new)[0], dict(both={}, live={}, wait={}))

    def test_missing_prior_dates_do_not_manufacture_signals(self):
        day = day_with([0, 1, 2])
        bad = dict(events={"tests": {}}, plans={"both": {"eligible": [day.q.stamps[2]]}})
        self.assertIsNone(select(day, {}, bad))


if __name__ == "__main__":
    unittest.main()
