import unittest

from strategies.m1_execution import order
from strategies.m1_intraday_density import zone
from strategies.m1_layer_shift import Shift, classify, freeze_shift, region, select
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


def band(lo, hi):
    return dict(lower=lo, upper=hi)


class ShiftTest(unittest.TestCase):
    def test_one_moving_edge_is_not_a_shift(self):
        for lo, hi, state in ((70, 90, "one_edge"), (80, 85, "one_edge"), (80, 90, "same"),
                              (70, 89, "down"), (81, 100, "up"), (81, 89, "narrower"),
                              (70, 93, "wider")):
            self.assertEqual(classify(band(80, 90), band(lo, hi)), state)
        self.assertEqual(classify(band(80, 90), None), "missing")

    def test_opposite_first_event_cancels_primary_and_does_not_reverse_the_trade(self):
        state = dict(shift="down", equal_width="up", new_closes="missing")
        self.assertEqual(select(state, "failure"), ["shift", "directional"])
        self.assertEqual(select(state, "success"), ["other", "equal_width"])
        for outcome in ("replaced", "cutoff", "gap", None):
            self.assertFalse(select(state, outcome))

    def test_unchanged_range_allows_recovery_but_not_directional_confirmation(self):
        state = dict(shift="same", equal_width="one_edge", new_closes="narrower")
        self.assertEqual(select(state, "success"), ["shift", "equal_width", "new_closes"])
        self.assertEqual(select(state, "failure"), ["other"])

    def test_equal_width_agrees_with_original_and_tied_or_sparse_zones_abstain(self):
        d = day_with([0, 0, 35, 1200, 1200, 0])
        z = zone(d, 5)
        self.assertEqual(region(d, 0, 5, z["width"]), band(z["lo"], z["hi"]))
        self.assertIsNone(region(d, 1, 5, 400))
        self.assertIsNone(region(d, 4, 5, 400))
        d.times[4:] += 1
        self.assertIsNone(region(d, 0, 5, 400))

    def test_new_closes_do_not_reuse_old_sample_or_read_later_bars(self):
        day = day_with([900, 900, 900, 900, 50, 65, 80, 900, 1200])
        old = dict(j=4, lower=320500, upper=321300)
        new = dict(j=7, lower=320490, upper=321290)
        row = freeze_shift(prefix(day, 8), old, new)
        self.assertGreater(row["equal_band"]["lower"], row["fresh_band"]["upper"])
        self.assertEqual(row["new_closes"], "down")
        day.q.op[8:] += 5200
        day.q.close[8:] += 5200
        self.assertEqual(freeze_shift(day, old, new), row)

    def test_break_signal_uses_bid_entry_and_priority_for_regular_order(self):
        day = day_with([0])
        planner = Shift.__new__(Shift)
        base = (order(day, 310, 1),)
        trades, details = planner.schedule(day, base, "shift", [8, 310], dict(failures=[8]))
        self.assertEqual(trades[0][:3], (8, -1, 319990))
        self.assertEqual([t[0] for t in trades], [8, 311])
        self.assertEqual(details["added"], [day.q.stamps[8]])


if __name__ == "__main__":
    unittest.main()
