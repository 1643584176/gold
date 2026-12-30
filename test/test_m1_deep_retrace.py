import unittest
from types import SimpleNamespace

import numpy as np

from strategies.m1_deep_retrace import describe, exposure, intervals, observe, response, verify_prefix
from strategies.m1_swing_retrace import resolve, setups


def fill(a, b, d=1, ounces=20):
    return dict(entry=a, exit=b, side=d, ounces=ounces)


class DeepRetraceTest(unittest.TestCase):
    def test_position_history_through_close_only(self):
        self.assertEqual(exposure([fill("a", "b"), fill("f", "g")], "b", "e", 1), "flat")
        self.assertEqual(exposure([fill("c", "d")], "b", "e", 1), "other")
        self.assertEqual(exposure([fill("c", "c")], "b", "e", 1), "other")
        self.assertEqual(exposure([fill("b", "f")], "b", "e", 1), "held")
        self.assertEqual(exposure([fill("b", "f", ounces=1)], "b", "e", 1), "other")
        self.assertEqual(exposure([fill("a", "c"), fill("d", "f")], "b", "e", 1), "other")
        self.assertEqual(exposure([fill("b", "e")], "b", "e", 1), "other")

    def test_symmetric_close_race_from_next_open(self):
        for side in (1, -1):
            op = 1000+side*np.array([0, 2, -3, -5])
            close = 1000+side*np.array([0, 3, -4, 10])
            result = response(op, close, 0, side, 1000+side*10, "gap")
            self.assertEqual((result["end"], result["distance"], result["elapsed"]), ("recover", 8, 3))
            close[2] = 1000-side*6
            self.assertEqual(response(op, close, 0, side, 1000+side*10, "gap")["end"], "extend")

    def test_no_open_jump_and_unresolved(self):
        op, close = np.array([100, 105]), np.array([100, 106])
        self.assertEqual(response(op, close, 0, 1, 105, "gap")["end"], "already_back")
        self.assertEqual(response(op, close, 0, 1, 110, "gap")["end"], "gap")
        self.assertEqual(response(op, close, 0, 1, 110, "cutoff")["end"], "cutoff")
        missing = response(op, close, 1, 1, 110, "gap")
        self.assertEqual((missing["end"], missing["stop"]), ("no_open", "gap"))

    def test_reversal_prefix_and_subsequent_entry_do_not_change_observation(self):
        close = np.array([100, 110, 150, 140, 130, 132, 140, 100])
        op, times = np.r_[100, close[:-1]], np.arange(len(close))
        stamps = list("abcdefgh")
        event, = setups(op[:5], close[:5], times[:5], 10)
        self.assertTrue(verify_prefix(op[:5], close[:5], times[:5], 10, event))
        self.assertFalse(verify_prefix(op[:6], close[:6], times[:6], 10, event))
        q = SimpleNamespace(stamps=stamps, op=op, close=close)
        day = SimpleNamespace(q=q, times=times, cutoff=7)
        previous = [dict(**event, bar="d", launch="b", **resolve(op, close, event, "cutoff"))]
        row, = observe(day, [fill("f", "g")], previous)
        self.assertEqual((row["bar"], row["state"], row["end"], row["decision"]),
                         ("e", "flat", "recover", "g"))
        day.times[6:] += 1
        row, = observe(day, [fill("a", "f")], previous)
        self.assertEqual((row["state"], row["end"]), ("held", "gap"))

    def test_intervals_skip_unresolved_without_counting_as_losses(self):
        rows = [dict(bar="2020-01-01", state=s, end=e)
                for s, e in (("flat", "gap"), ("flat", "recover"), ("held", "extend"))]
        self.assertEqual(describe(rows)["rate"], .5)
        self.assertEqual(intervals(rows)["flat_minus_held_pp"], [100., 100.])
        self.assertIsNone(describe(rows[:1])["rate"])
        self.assertNotIn("flat_minus_held_pp", intervals(rows[:2]))
