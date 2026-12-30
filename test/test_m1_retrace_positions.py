import unittest
from types import SimpleNamespace

import numpy as np

from strategies.m1_retrace_positions import checkpoints, position


class PositionTest(unittest.TestCase):
    def test_position_at_close_and_micro_day(self):
        fills = [dict(entry="a", exit="c", side=1, ounces=20),
                 dict(entry="d", exit="e", side=-1, ounces=1)]
        self.assertEqual(position(fills, "a", 1), ("aligned", "a"))
        self.assertEqual(position(fills, "b", -1), ("opposed", "a"))
        self.assertEqual(position(fills, "c", 1), ("flat", None))
        self.assertEqual(position(fills, "d", -1), ("micro", "d"))

    def test_first_large_close_and_no_gap(self):
        q = SimpleNamespace(stamps=list("abcdef"), op=np.full(6, 100),
                            close=np.array([101, 99, 96, 94, 95, 96]))
        day = SimpleNamespace(q=q, times=np.arange(6))
        fills = [dict(entry="b", exit="e", side=-1, ounces=20)]
        event = dict(launch="a", bar="e", side=-1, unit=1, first=True, end="recover")
        item = checkpoints(day, fills, event)
        self.assertEqual(item["times"]["large"], "c")
        self.assertEqual(item["states"]["large"], ("aligned", "b"))
        self.assertEqual(item["states"]["reversal"], ("flat", None))
        day.times[2:] += 1
        self.assertIsNone(checkpoints(day, fills, event))
