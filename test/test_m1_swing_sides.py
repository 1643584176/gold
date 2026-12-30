import unittest
from types import SimpleNamespace

import numpy as np

from strategies.m1_swing_sides import counts, observe, passage


def event(stamp, side=1, end="reversal"):
    return dict(bar=stamp, side=side, end=end, unit=10, steps=2, features={}, daily_first=stamp == "a")


def day_for(close, times):
    close = np.array(close)
    q = SimpleNamespace(op=np.r_[close[0], close[:-1]], close=close, stamps=list("abcdefg"))
    return SimpleNamespace(q=q, cutoff=len(times), times=np.array(times))


class SwingSidesTest(unittest.TestCase):
    def test_next_open_origin_and_first_hit_mirror(self):
        for side in (-1, 1):
            close = 100+side*np.array([0, 40, -35, 60])
            op = 100+side*np.array([0, 5, 40, -35])
            self.assertEqual(passage(op, close, 0, side, 10, "gap"), ("opposite", 2))
            self.assertEqual(passage(op, close, 0, -side, 10, "gap"), ("same", 2))
            self.assertEqual(passage(op, close, 3, side, 10, "cutoff"), ("cutoff", None))

    def test_gap_stops_the_window_without_assigning_direction(self):
        day = day_for([100, 110, 160, 200], [0, 1, 3, 4])
        events = [event("a", end="gap"), event("b", end="gap"), event("c", end="target")]
        rows = observe(day, events, events)
        self.assertEqual([r["path"] for r in rows], ["gap", "gap", "same"])
        self.assertEqual([r["separate"] for r in rows], [True, False, True])
        self.assertEqual(rows[0]["labels"], dict(either=False, follows=None))
        self.assertNotIn("same_given_hit", counts(rows[:2]))

    def test_the_first_reversal_can_precede_a_same_side_hit(self):
        day = day_for([100, 90, 140, 100], [0, 1, 2, 3])
        events = [event("a"), event("b"), event("c")]
        rows = observe(day, events, events)
        self.assertEqual([r["path"] for r in rows], ["same", "same", "opposite"])
        self.assertEqual([r["separate"] for r in rows], [True, False, True])
        self.assertEqual(rows[0]["hit"], "c")
        self.assertIsNone(observe(day, events[:1], [event("b")]))

    def test_direction_conditioned_on_hits_and_reversals_on_same_side_hits(self):
        rows = [dict(bar="2026-01-02", steps=2, path=path, end=end)
                for path, end in [("same", "target"), ("same", "reversal"),
                                  ("opposite", "reversal"), ("cutoff", "cutoff")]]
        stats = counts(rows)
        self.assertEqual(stats["same_given_hit"], [2/3, 2/3])
        self.assertEqual(stats["reversal_given_same"], [.5, .5])
