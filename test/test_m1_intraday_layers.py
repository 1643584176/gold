import unittest

from strategies.m1_execution import order
from strategies.m1_intraday_layers import Layers, layers, zone_change
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


def pair(tail):
    day = day_with([1400, 1100, 10, 600, 400, 5]+tail)
    rows = [dict(j=2, high=321400, median2=642200), dict(j=5, high=320600, median2=640800)]
    return day, rows


class LayersTest(unittest.TestCase):
    def test_distinguish_a_shift_from_one_edge_moving(self):
        outer = dict(lower=80, upper=90)
        for lo, hi, state in ((80, 90, "same"), (81, 91, "up"), (79, 89, "down"),
                              (81, 90, "narrower"), (80, 95, "wider")):
            self.assertEqual(zone_change(outer, dict(lower=lo, upper=hi)), state)

    def test_later_recovery_counts_once_and_only_a_waiting_plan_takes_it(self):
        day, rows = pair([400, 850, 1100, 1200])
        entries, labels, tests = layers(day, rows)
        self.assertEqual(labels, {7: "below_older", 9: "older"})
        self.assertEqual(entries["latest"], [7])
        self.assertEqual(entries["inside"], [7])
        self.assertEqual(entries["clear"], [])
        self.assertEqual(entries["wait"], [9])
        self.assertEqual(entries["race"], [9])
        self.assertEqual(tests[7]["first"], "success")
        self.assertEqual(tests[7]["floor"], 320005)
        self.assertEqual(tests[7]["end"], "released")

    def test_both_on_one_close_or_no_older_level(self):
        day, rows = pair([1100, 1200])
        for values, expected in ((rows, "both"), (rows[1:], "single")):
            entries, labels, tests = layers(day, values)
            self.assertEqual(labels, {7: expected})
            self.assertFalse(tests)
            for m in ("latest", "clear", "wait"):
                self.assertEqual(entries[m], [7])

    def test_only_strict_lower_close_can_defeat_the_frozen_low(self):
        day, rows = pair([420, 5, 4, -35, 1300])
        day.q.low[7] = 315000
        entries, labels, tests = layers(day, rows)
        self.assertEqual(tests[7]["first"], "failure")
        self.assertEqual(entries["race"], [9])
        self.assertEqual(entries["failure"], [9])
        self.assertEqual(entries["success"], [])
        self.assertEqual(entries["release"], [11])
        self.assertEqual(entries["wait"], [11])

    def test_new_return_replaces_local_test_even_if_lower_on_same_close(self):
        day, rows = pair([420, 0, 200, 1300])
        rows.append(dict(j=7, high=320420, median2=640400))
        entries, labels, tests = layers(day, rows)
        self.assertEqual(tests[7]["end"], "replaced")
        self.assertNotIn("first", tests[7])
        self.assertEqual(entries["inside"], [7, 9])
        self.assertEqual(entries["release"], [10])
        self.assertEqual(entries["failure"], [])

    def test_gap_before_next_open_or_liquidation_cancels_wait(self):
        day, rows = pair([420, 1100, 1300])
        for mode in ("gap", "cutoff"):
            view = day._replace(times=day.times.copy())
            if mode == "gap":
                view.times[8:] += 1
            else:
                view = view._replace(cutoff=8)
            entries, _, tests = layers(view, rows)
            self.assertEqual(tests[7]["end"], mode)
            self.assertFalse(entries["wait"])
            self.assertFalse(entries["race"])

    def test_older_pending_levels_use_highest_median_without_rounding(self):
        day, rows = pair([420, 1100, 1101])
        rows.insert(1, dict(j=3, high=321200, median2=642201))
        entries, labels, tests = layers(day, rows)
        self.assertEqual(tests[7]["ceiling2"], 642201)
        self.assertEqual(labels[8], "older")
        self.assertEqual(entries["wait"], [9])
        self.assertEqual(entries["release"], [9])

    def test_pending_quote_and_later_collapse_do_not_leak(self):
        day, rows = pair([445, 2, 1500, 900])
        view = prefix(day, 7)
        entries, _, tests = layers(view, rows)
        self.assertEqual(entries["inside"], [7])
        self.assertNotIn("first", tests[7])
        self.assertEqual(tests[7]["end"], "pending")
        day.q.op[7:] += 8500
        self.assertEqual(layers(day, rows)[0]["inside"], [7])

    def test_first_break_selects_side_with_standard_original_priority(self):
        day, rows = pair([420, 0, 1300])
        choices, _, tests = layers(day, rows)
        base = (order(day, 310, 1),)
        study = Layers.__new__(Layers)
        fills, info = study.schedule(day, base, "race", choices["race"], dict(tests=tests))
        self.assertEqual(fills[0][:2], (8, -1))
        self.assertEqual(info["added"], [day.q.stamps[8]])
        self.assertGreater(fills[1][0], fills[0][4])


if __name__ == "__main__":
    unittest.main()
