import unittest

from strategies.m1_execution import order
from strategies.m1_market import prefix
from strategies.m1_shift_timing import plan, progress, unanimous, worst_before
from test_m1_intraday_wave import day_with


class TimingTest(unittest.TestCase):
    def test_all_winning_edges_must_move_in_the_same_direction(self):
        x = dict(shift="up", old_band=[0, 12], new_band=[3, 15], old_width=10, new_width=10)
        self.assertTrue(unanimous(x))
        self.assertFalse(unanimous(dict(x, new_band=[2, 15])))
        self.assertFalse(unanimous(dict(x, new_width=9)))
        self.assertTrue(unanimous(dict(x, shift="down", old_band=[3, 15], new_band=[0, 12])))

    def test_progress_does_not_wait_for_a_later_resolution(self):
        day = day_with([100, 140, 100, 99, -20])
        args = 1, -1, 320000, 640400
        self.assertIsNone(progress(prefix(day, 3), *args, set()))
        self.assertEqual(progress(prefix(day, 4), *args, set()), 4)
        self.assertEqual(progress(day, *args, {4}), 4)
        day.q.op[4] = 325000
        self.assertEqual(progress(day, *args, set()), 4)

    def test_replacement_and_conflicting_close_cancel_open_instruction(self):
        day = day_with([100, 200, 90, -200])
        self.assertIsNone(progress(day, 1, -1, 320000, 640400, set()))
        self.assertIsNone(progress(day, 1, 1, 320000, 640400, {1}))
        day.times[2:] += 1
        self.assertIsNone(progress(day, 1, 1, 320000, 640400, set()))

    def test_solo_does_not_restore_baseline_and_does_not_queue_blocked_events(self):
        day = day_with([0])
        base = (order(day, 310, 1),)
        full, reduced, _ = plan(day, base, {5: -1, 311: 1}, True)
        self.assertEqual([t[:2] for t in full], [(5, -1)])
        self.assertEqual([t[:2] for t in reduced], [(311, 1)])
        self.assertEqual(plan(day, base, {}, True)[:2], ((), ()))
        self.assertEqual(plan(day, base, {}, False)[0], base)

    def test_adverse_excursion_excludes_later_confirmation_bar_and_prices_after_exit(self):
        day = day_with([0, 0, 0, 0, 0])
        t = dict(price=320030, side=1, pnl=-2000)
        day.q.low[3:] = 315000
        self.assertEqual(worst_before(day, 1, 5, 3, t), 1600)
        self.assertEqual(worst_before(day, 1, 3, 5, t), 2000)
        day.q.spread[1] = 75
        short = dict(price=319990, side=-1, pnl=1300)
        self.assertEqual(worst_before(day, 1, 3, 5, short), 2700)


if __name__ == "__main__":
    unittest.main()
