import unittest

from strategies.m1_intraday_descent import context, descent, entries, freeze, observe, reference_state
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


def example(tail):
    path = [0, 320]*5+[600, 1200, 800, 640, 110]+tail
    return day_with(path, n=len(path)+1)


class DescentTest(unittest.TestCase):
    def test_new_rebound_can_leave_an_older_level_unrecovered(self):
        day = day_with([1300, 1000, 10, 600, 400, 5, 420, 1020, 0])
        first = dict(j=2, high=321300, median2=642000, hit={"median": 8})
        later = dict(j=5, high=320600, median2=640800, hit={"median": 7})
        self.assertEqual(reference_state(day, [first, later]), {7: "below_older", 8: "older"})
        day.q.close[6] = 321100
        first["hit"] = {"median": 7}
        self.assertEqual(reference_state(day, [first, later]), {7: "both"})
        day.times[4:] += 1
        first["hit"] = {"end": "gap"}
        self.assertEqual(reference_state(day, [first, later]), {7: "single"})

    def test_range_frozen_on_first_return_before_any_recovery(self):
        d = example([420, 770, 1300, 60])
        rows, _ = freeze(prefix(d, 15))
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["j"], r["start"], r["peak"], r["n"], r["median2"]),
                         (14, 10, 11, 2, 641440))
        self.assertEqual(freeze(d)[0][0], r)
        orders, _ = entries(d, r)
        self.assertEqual([orders[k] for k in ("arrival", "edge", "median", "middle")], [15, 16, 17, 18])
        self.assertEqual(orders["before_high"], 17)
        self.assertEqual(orders["held"], 17)
        self.assertNotIn("swept", orders)

    def test_last_peak_and_original_closes_give_odd_median(self):
        d = day_with([0, 1300, 600, 1300, 710, 490, 765, 60])
        r = descent(d, 7, 319900, 320400)
        self.assertEqual((r["peak"], r["n"], r["median2"]), (3, 3, 641420))

    def test_no_rounding_of_half_cent_or_lookahead_from_pending_open(self):
        d = day_with([0, 1200, 801, 640, 50, 720, 721, 1500, 1300])
        r = descent(d, 4, 319900, 320400)
        self.assertEqual(r["median2"], 641441)
        self.assertNotIn("median", observe(prefix(d, 6), r))
        self.assertEqual(observe(prefix(d, 7), r)["median"], 7)
        d.q.op[7] = 325000
        self.assertEqual(observe(d, r)["median"], 7)

    def test_through_floor_on_close_and_prior_high_are_independent(self):
        d = example([-120, 550, 820, 1000])
        d.q.high[16] = 321300
        row = freeze(d)[0][0]
        orders, hit = entries(d, row)
        self.assertEqual((hit["depth"], hit["peak_state"]), ("swept", "prior"))
        self.assertIn("swept", orders)
        self.assertNotIn("before_high", orders)
        d.q.high[16] = 320570
        d.q.high[17] = 321200
        self.assertEqual(observe(d, row)["peak_state"], "simultaneous")

    def test_gap_consumes_pending_trigger_even_if_later_crossed(self):
        for k in (15, 16, 17):
            d = example([450, 780, 900, 1050])
            d.times[k:] += 1
            row = freeze(d)[0][0]
            selected, hit = entries(d, row)
            self.assertEqual(hit["end"], "gap")
            self.assertNotIn("median", selected)

    def test_missing_descent_and_no_intermediate_close_are_not_invented(self):
        d = example([800, 800])
        d.times[13:] += 1
        self.assertFalse(freeze(d)[0])
        self.assertIsNone(descent(day_with([0, 1600, 90]), 2, 319900, 320400))
        self.assertIsNone(descent(day_with([0, 1600, 700, -100]), 3, 320000, 320400))

    def test_no_recovery_or_fill_on_liquidation_bar(self):
        d = example([420, 750])
        orders, hit = entries(d, freeze(d)[0][0])
        self.assertIn("edge", orders)
        self.assertNotIn("median", orders)
        self.assertEqual(hit["end"], "cutoff")

    def test_new_signal_is_independent_of_later_expansion(self):
        d = example([420, 770, 1300, 820])
        standalone, _ = context(d, [])
        follow, _ = context(d, [(18, "expand", 1)])
        self.assertEqual(standalone["all_day"], [])
        self.assertEqual(standalone["median"], [17])
        self.assertEqual(follow["median"], standalone["median"])
