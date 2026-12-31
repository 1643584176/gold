import unittest

from strategies.m1_shift_holding import apart, boundary, execute, pairs
from test_m1_intraday_wave import day_with


class HoldingTest(unittest.TestCase):
    def test_half_open_zones_and_mirrored_exits(self):
        day = day_with([0, 0, 1200, 50, 0])
        row = dict(old_band=[1, 10], new_band=[10, 15], first="success")
        self.assertTrue(apart(row))
        for band, end1, end2 in (([10, 15], day.cutoff, 4), ([9, 15], 4, day.cutoff)):
            signals = {1: dict(row, new_band=band)}
            for mode, expected in (("apart", end1), ("overlap", end2)):
                tr = execute(day, 1, 1, signals=signals, policy=mode)
                self.assertEqual(tr[4], expected)
                self.assertEqual(tr[3], 318400)

    def test_opposite_close_after_break_uses_half_cent_and_next_ask(self):
        day = day_with([0, 80, 100, 101, 10])
        day.q.spread[3] = 41
        tr = boundary(day, 1, -1, dict(ceiling2=640201))
        self.assertEqual(tr[4:6], (4, 320051))
        day.q.high[2] = 325000
        self.assertEqual(boundary(day, 1, -1, dict(ceiling2=640201))[4], 2)

    def test_floor_equality_does_not_exit_and_gap_does_not_create_a_fill(self):
        day = day_with([20, 0, -1, 10, -5, 11])
        self.assertEqual(boundary(day, 1, 1, dict(floor=320000))[4], 3)
        day.times[3:] += 2
        self.assertEqual(boundary(day, 1, 1, dict(floor=320000))[4], 5)

    def test_occupancy_and_same_entry_exit_changes_are_separate(self):
        t = dict(entry="a", exit="b", price=100, fill=150, side=1, stop=80, ounces=20, pnl=600)
        result = pairs([dict(t, exit="d", pnl=800)], [t, dict(t, entry="c", pnl=-350)])
        self.assertEqual(result, dict(common=1, changed={"a": 200}, gain=550, unmatched=350))
        repriced = pairs([dict(t, fill=145, pnl=500)], [t])
        self.assertEqual(repriced["changed"], {"a": -100})
        self.assertEqual(repriced["unmatched"], 0)


if __name__ == "__main__":
    unittest.main()
