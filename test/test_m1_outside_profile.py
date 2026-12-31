import unittest

import numpy as np

from strategies.m1_market import prefix
from strategies.m1_outside_profile import classify, observe, signals
from strategies.m1_outside_profile_review import independent_band, matched, observed_marks, race, support
from strategies.m1_prior_excursion import band
from test_m1_intraday_wave import day_with


ZONE = dict(lower=320000, upper=320010, count=10, width=5)


class OutsideProfileTest(unittest.TestCase):
    def test_outside_only_and_first_available_open(self):
        day = day_with([5, 11, 12, 8, 60, 90], n=8)
        row = observe(day, 1, 4, 1, ZONE)
        self.assertEqual((row["duration"], row["excess"], row["depth"]), (2, 1, 1))
        self.assertEqual((row["new"]["count"], row["state"]), (2, "overlap"))
        self.assertEqual(observe(prefix(day, 4), 1, 4, 1, ZONE), row)
        day.q.close[4:] = 310000
        self.assertEqual(observe(day, 1, 4, 1, ZONE), row)
        self.assertIsNone(observe(day, 1, 3, 1, ZONE))

    def test_half_open_boundary_equivalence_in_both_directions(self):
        up = observe(day_with([9, 10, 14, 9], n=6), 1, 4, 1, ZONE)
        down = observe(day_with([0, -1, -5, 0], n=6), 1, 4, -1, ZONE)
        for row in (up, down):
            self.assertEqual((row["state"], row["depth"], row["excess"]), ("separate", 0, 0))
        self.assertEqual(up["new"]["lower"], ZONE["upper"])
        self.assertEqual(down["new"]["upper"], ZONE["lower"])

    def test_earlier_return_gap_and_wrong_side_are_invalid(self):
        day = day_with([2, 11, 3, 18, 9], n=8)
        self.assertIsNone(observe(day, 1, 5, 1, ZONE))
        self.assertIsNone(observe(day, 1, 3, -1, ZONE))
        day.times[3:] += 1
        self.assertIsNone(observe(day, 1, 3, 1, ZONE))

    def test_retain_ambiguous_and_unaffected_instructions(self):
        labels = ("single", "unclear", "opposite", "direct", "overlap", "separate")
        rows = {i: dict(k=i, side=-1, width=5, state=s) for i, s in enumerate(labels, 1)}
        paths = signals(rows)
        self.assertEqual(set(paths["weave_apart"]), set(range(1, 7)))
        self.assertEqual(set(paths["skip_overlap_apart"]), {1, 2, 3, 4, 6})
        self.assertEqual(set(paths["skip_separate_apart"]), {1, 2, 3, 4, 5})
        self.assertEqual(paths["skip_overlap_apart"][6], (-1, 5))

    def test_direct_needs_no_future_return_or_data(self):
        day = day_with([0, 11, 7], n=5)
        event = dict(weave=2, first=2, band=ZONE, side=1, opens=dict(weave=day.q.stamps[2]))
        direct = classify(day, {"a": event})
        event.update(pullback=3, outcome="return")
        self.assertEqual(classify(day, {"a": event}), direct)
        self.assertIsNone(classify(day, {"a": event, "b": event}))

    def test_rebuild_tied_intervals_independently(self):
        for prices in ([11], [13, 11], [14, 10], [10, 12, 20, 21], [13, 12, 3, 10, 10]):
            self.assertEqual(independent_band(prices, 5), band(np.array(prices), 5))

    def test_race_stops_before_gap_and_does_not_use_return_bar(self):
        day = day_with([0, 10, 14, 9, 8, 4, 18], n=9)
        row = observe(day, 1, 4, 1, ZONE)
        self.assertEqual(race(day, row), "reverse")
        day.times[6:] += 2
        self.assertEqual(race(day, row), "gap")

    def test_equal_cell_weights_and_strict_duration(self):
        row = dict(state="overlap", duration=2, side=1, excess=1, depth=0, width=5, span=8)
        rows = {"2025a": row, "2025b": row, "2025c": dict(row, state="separate", duration=3),
                "2026a": row, "2025d": dict(row, state="separate", side=-1)}
        results = {k: "follow" if k.endswith("a") else "reverse" for k in rows}
        data = matched(rows, results)
        self.assertEqual(data["all"]["weight"], 1)
        self.assertEqual(data["all"]["outcomes"]["overlap"]["follow"], .5)
        self.assertEqual(data["all"]["outcomes"]["separate"]["reverse"], 1)
        self.assertNotIn("2026", data)
        self.assertEqual(matched(rows, results, exact=True), {})

    def test_support_is_diagnostic_only(self):
        rows = {"a": dict(state="overlap", new=dict(count=11)), "b": dict(state="single")}
        result = support(rows, {"a": dict(band=ZONE)}, {"weave_apart": {}, "solo_weave_apart": {"a"}})
        self.assertEqual(result["signals"]["overlap"], {"more": 1})
        self.assertEqual(result["weave_apart"]["overlap"], {})
        self.assertEqual(result["solo_weave_apart"]["overlap"], {"more": 1})

    def test_executable_marks_include_cost_and_exclude_exit_bar(self):
        day = day_with([0, -55, -60, -400], n=6)
        trade = dict(side=-1, price=320000, ounces=20, exit=day.q.stamps[3], pnl=-10)
        row = dict(k=1, width=5, state="overlap")
        marks = observed_marks(day, trade, row)
        self.assertEqual(marks["first"], day.q.stamps[1])
        self.assertEqual(marks["best"], 200)
        day.times[3:] += 1
        self.assertEqual(observed_marks(day, trade, row)["best"], 100)


if __name__ == "__main__":
    unittest.main()
