import unittest

from strategies.m1_excursion_review import symmetric
from strategies.m1_excursion_state import links, trace, verified
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


ZONE = {"lower": 319900, "upper": 320100}


class ExcursionTest(unittest.TestCase):
    def test_first_close_is_included_and_a_tie_does_not_clear_it(self):
        day = day_with([100, 200, 0, 100, 200, 30, 201, 0])
        result = verified(day, 1, 1, ZONE, set())
        self.assertEqual((result["first"], result["pullback"], result["second"], result["barrier"]),
                         (1, 3, 4, 7))
        self.assertEqual((result["extreme"], result["ties"], result["trips"]), (320200, 1, 1))
        self.assertEqual((result["phase"], result["phase_side"]), (7, 1))
        self.assertEqual((result["race"], result["trigger"]), (3, "return"))
        day.q.close[6] = 319899
        changed = verified(day, 1, 1, ZONE, set())
        self.assertEqual((changed["barrier_side"], changed["end"]), (-1, "opposite"))
        for k in ("first", "pullback", "extreme", "second", "race"):
            self.assertEqual(result[k], changed[k])

    def test_downward_extreme_and_half_open_opposite_edge(self):
        day = day_with([-101, -301, -100, -301, 99, 100, -400])
        result = verified(day, 1, -1, ZONE, set())
        self.assertEqual((result["extreme"], result["extended"]), (319699, True))
        self.assertEqual((result["phase"], result["phase_side"]), (3, -1))
        self.assertEqual((result["second"], result["second_side"]), (4, -1))
        self.assertEqual((result["barrier"], result["barrier_side"]), (6, 1))
        self.assertEqual((result["race"], result["trigger"]), (2, "progress"))

    def test_progress_is_available_before_a_return_and_cannot_rearm(self):
        day = day_with([150, 340, 350, 500, 100, 0, -200])
        initial = trace(prefix(day, 3), 1, 1, ZONE, set())
        self.assertEqual(initial["race"], 3)
        self.assertNotIn("pullback", initial)
        self.assertNotIn("extreme", initial)
        row = verified(day, 1, 1, ZONE, set())
        self.assertEqual((row["race"], row["pullback"], row["phase"]), (3, 6, 6))
        self.assertEqual(row["extreme"], 320500)

    def test_never_returning_yields_no_delayed_entry(self):
        day = day_with([110, 350, 450, 700, 800], n=5)
        row = verified(day, 1, 1, ZONE, set())
        self.assertEqual((row["end"], row["race"]), ("cutoff", 2))
        for key in ("pullback", "second", "barrier", "phase", "extreme"):
            self.assertNotIn(key, row)
        self.assertIsNone(trace(day, 1, -1, ZONE, set()))

    def test_new_confirmation_and_gap_take_precedence_over_price(self):
        day = day_with([101, 0, 200, 250])
        row = verified(day, 1, 1, ZONE, {3})
        self.assertEqual((row["pullback"], row["end"]), (2, "replaced"))
        self.assertNotIn("second", row)
        self.assertNotIn("barrier", row)
        day.times[3:] += 1
        row = verified(day, 1, 1, ZONE, set())
        self.assertEqual(row["end"], "gap")
        self.assertNotIn("barrier", row)

    def test_wicks_do_not_define_a_return_or_extreme(self):
        day = day_with([100, 115, -105, 90, 116])
        day.q.high[1] += 2000
        row = verified(day, 1, 1, ZONE, set())
        self.assertEqual((row["pullback"], row["extreme"], row["barrier"]), (4, 320115, 5))

    def test_equal_distances_allow_different_first_hits_at_each_scale(self):
        day = day_with([150, 400, 0, -101, 200, 401, 420])
        row = verified(day, 1, 1, ZONE, set())
        result = symmetric(day, row, set())
        self.assertEqual((result["ahead"], result["behind"]), (401, 101))
        self.assertEqual((result["near"], result["far"]), ("opposite", "same"))
        self.assertNotIn("far", symmetric(day, row, {6}))

    def test_matched_prices_require_same_direction_and_actual_fills(self):
        day = day_with([100, 0, -120])
        first, entry = day.q.stamps[1:3]
        days = {day.date: dict(events={first: dict(first=1, second=2,
                                                    opens=dict(first=first, second=entry))})}
        before = {first: dict(side=-1, pnl=-400, price=320150)}
        after = {entry: dict(side=-1, pnl=-450, price=320050)}
        self.assertEqual(links(days, [], after, before, "second")[first]["price_cost"], 100)
        after[entry]["side"] = 1
        self.assertNotIn("price_cost", links(days, [], after, before, "second")[first])
        active = dict(entry=first, exit=entry)
        self.assertEqual(links(days, [active], {}, before, "second")[first]["access"], "original_or_micro")


if __name__ == "__main__":
    unittest.main()
