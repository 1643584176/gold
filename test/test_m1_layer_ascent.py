import unittest

from strategies.m1_layer_ascent import ascent, compare, merge, observe, overlaps, plan
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


def sample(tail, up=False):
    day = day_with([-1400, -1100, -10, -600, -400, -5, -420, *tail])
    bands = [(319955, 320095), (319900, 320055)]
    if up:
        bands.reverse()
    return day, [ascent(day, j, *b) for j, b in zip((2, 5), bands)]


class AscentTest(unittest.TestCase):
    def test_last_equal_low_and_exact_half_cent_median(self):
        day = day_with([-115, -73, -115, -66, -31, 0, 100])
        row = ascent(day, 5, 320000, 320100)
        self.assertEqual((row["trough"], row["n"], row["median2"]), (2, 2, 639903))
        self.assertIsNone(ascent(day, 5, 319970, 320000))
        self.assertIsNone(ascent(day, 5, 319969, 320099))
        self.assertIsNone(ascent(day, 1, 319927, 320100))
        day.times[4:] += 1
        self.assertIsNone(ascent(day, 5, 320000, 320100))

    def test_old_median_touch_uses_the_following_open(self):
        day, rows = sample([-1100, 90])
        self.assertEqual(observe(prefix(day, 7), rows)[0], {})
        for view in (prefix(day, 8), day):
            orders, tests = observe(view, rows)
            self.assertEqual(orders, {8: -1})
            row = tests[day.q.stamps[7]]
            self.assertEqual((row["high"], row["target2"], row["local2"]), (319995, 637800, 639200))
            self.assertEqual(row["boundary"], "median")

    def test_high_requires_strict_break_and_the_first_crossing_wins(self):
        day, rows = sample([-5, -4, -1100], up=True)
        self.assertEqual(observe(day, rows)[0], {9: 1})
        day, rows = sample([-5, -4, -1100])
        self.assertEqual(observe(day, rows)[0], {})
        rows[0]["lower"] = rows[1]["lower"]
        self.assertEqual(observe(day, rows)[0], {})

    def test_gap_and_new_return_cancel_old_test(self):
        day, rows = sample([5, -1100], up=True)
        self.assertEqual(observe(day, rows)[0], {8: 1})
        replacement = dict(rows[1], j=7)
        cancelled, tests = observe(day, rows+[replacement])
        self.assertNotIn(8, cancelled)
        self.assertEqual(tests[day.q.stamps[7]]["status"], "replaced")
        day.times[8:] += 1
        cancelled, tests = observe(day, rows)
        self.assertEqual(cancelled, {})
        self.assertEqual(tests[day.q.stamps[7]]["status"], "gap")

    def test_merge_sorts_deduplicates_and_skips_conflicts(self):
        orders, shared, conflicts = merge({4: 1, 7: 1, 9: -1}, {7: -1, 2: 1, 9: -1})
        self.assertEqual(list(orders.items()), [(2, 1), (4, 1), (9, -1)])
        self.assertEqual((shared, conflicts), ([9], [7]))

    def test_real_spread_real_stop_and_no_early_defensive_order(self):
        for up, tail, side in ((True, [5, 7], 1), (False, [-1100, -1095], -1)):
            day, rows = sample(tail, up)
            day.q.spread[7] = 43
            orders, _ = observe(day, rows)
            full, reduced, details = plan(day, (), orders, True)
            price = int(day.q.op[8])+(53 if up else -10)
            stop = int(day.q.close[7])-side*((int(day.q.close[7])+199)//200)+(0 if up else 43)
            self.assertEqual(full[0][:4], (8, side, price, stop))
            self.assertEqual((reduced, details["reduced"]), ((), {}))

    def test_entry_on_another_positions_exit_is_still_covered(self):
        day, _ = sample([])
        a, b, c = day.q.stamps[:3]
        plans = {"prior": {"eligible": [a]}, "rise": {"eligible": [b, c]}}
        days = {day.date: dict(plans=plans, shared=[], conflicts=[])}
        first = dict(entry=a, exit=b)
        self.assertEqual(overlaps(days, {"both": [first]}, {a: first}, "both"),
                         {b: "prior", c: "flat_skipped"})

    def test_compare_same_start_and_profit_day_are_separate(self):
        books = {"x-0-0": [{"d": 100, "e": 0}], "y-0-0": [{"d": -1, "e": 101}]}
        windows = {"x": [["d", "", "failed_timeout"]], "y": [["d", "", "target_reached"]]}
        result = compare(books, windows, "x", "y")
        self.assertEqual(result["profit"], {"gained": ["e"], "lost": ["d"]})
        self.assertEqual(result["targets"], {"gained": ["d"], "lost": []})


if __name__ == "__main__":
    unittest.main()
