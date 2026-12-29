import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_setup import swings, choices


def tape(points, start=360):
    p = 200000+np.array(points)
    n = len(p)
    q = QuoteBlock(list(range(n)), p.copy(), p+10, p-10, p.copy(), np.full(n, 20))
    return Day("2020-01-02", q, np.arange(start, start+n), n-1, n-1)


class ShrinkingSwingsTest(unittest.TestCase):
    def test_coil_confirmation_break_and_return_use_distinct_closes(self):
        day = tape([0, -400, -60, -250, -100, 10, -10, 0, 0])
        slots = choices(day, failures=True)
        bounce = slots["coil_bounce"]
        self.assertEqual((bounce.k, bounce.side, bounce.pivots), (5, 1, (0, 1, 2, 3)))
        self.assertEqual((bounce.first, bounce.second, bounce.level), (400, 190, 200000))
        self.assertEqual(slots["break"].k, 6)
        self.assertEqual(slots["back"][:2], (7, -1))
        for name in ("bounce", "break", "back"):
            event = slots[name]
            self.assertEqual(choices(prefix(day, event.k), failures=True)[name], event)
            self.assertNotIn(name, choices(prefix(day, event.k-1), failures=True))

    def test_symmetry_and_strict_close_beyond_both_peaks(self):
        day = tape([0, 400, 60, 250, 100, 0, -1, 0, 0])
        day.q.low[5] -= 500
        self.assertEqual(choices(day)["break"][:2], (7, -1))
        self.assertEqual(choices(day)["coil_bounce"][:2], (5, -1))

    def test_first_turn_before_break_invalidates_the_old_breakout(self):
        day = tape([0, -400, -60, -250, -100, -230, 10, 0, 0])
        slots = choices(day, failures=True)
        self.assertEqual(slots["coil_stall"][:2], (6, -1))
        self.assertEqual(slots["coil_break"].pivots, (2, 3, 4, 5))
        self.assertNotEqual(slots["coil_stall"].pivots, slots["coil_break"].pivots)

    def test_single_close_can_both_confirm_and_break(self):
        day = tape([0, -400, 100, -100, 120, 0, 0])
        slots = choices(day)
        self.assertEqual(slots["step_bounce"].k, 5)
        self.assertEqual(slots["step_break"].k, 5)

    def test_higher_low_alone_does_not_imply_contraction(self):
        day = tape([0, -400, 250, -200, 270, 0, 0])
        slots = choices(day)
        self.assertIn("higher_break", slots)
        self.assertNotIn("break", slots)

    def test_do_not_cross_gaps_or_use_stale_pivots_after_stop(self):
        day = tape([0, -400, -60, -250, -100, 10, 0, 0])
        self.assertIn("break", choices(day, after=2))
        self.assertNotIn("break", choices(day, after=3))
        day.times[3:] += 2
        self.assertFalse(choices(day))

    def test_no_entry_at_liquidation_or_across_missing_minute(self):
        day = tape([0, -400, -60, -250, -100, 10, 0])
        self.assertNotIn("break", choices(day))
        day.times[5:] += 1
        self.assertFalse(list(swings(day)))

    def test_noise_smaller_than_three_spreads_cannot_confirm_a_turn(self):
        day = tape([0, -400, -60, -250, -100, 10, 0, 0])
        day.q.spread[0] = 80
        self.assertFalse(choices(day))

    def test_each_fired_signal_reproduces_on_its_own_prefix(self):
        rng = np.random.default_rng(503)
        day = tape(np.cumsum(rng.integers(-240, 241, size=300)), start=300)
        day.times[150:] += 10
        for after in (None, 135):
            slots = choices(day, after=after, failures=True)
            self.assertIn("break", slots)
            self.assertIn("back", slots)
            for key, event in slots.items():
                view = prefix(day, event.k)
                self.assertEqual(choices(view, after=after, failures=True)[key], event)
                self.assertGreaterEqual(day.times[event.k], 360)
                self.assertEqual(day.times[event.k]-day.times[event.pivots[0]],
                                 event.k-event.pivots[0])
