import unittest
from collections import Counter, defaultdict

from strategies.m1_price_line import Point, first_touch, mark, minimum_path, segments, study_touches, touches


def candle(op, high, low, close):
    return Point(op, close, 20, high, low)


class PriceLineTest(unittest.TestCase):
    def test_open_can_determine_first_side_even_with_both_extremes(self):
        self.assertEqual(first_touch(candle(102, 104, 96, 99), 100, 2), 1)
        self.assertEqual(first_touch(candle(97, 104, 96, 103), 100, 2), -1)
        self.assertEqual(first_touch(candle(100, 102, 98, 102), 100, 2), 0)
        self.assertIsNone(first_touch(candle(100, 101, 99, 101), 100, 2))

    def test_wick_then_close_reanchors_without_reusing_extremes(self):
        line = [candle(100, 105, 99, 101), candle(101, 102, 99, 99), candle(99, 101, 99, 99)]
        self.assertEqual(list(touches(line, 2)), [(0, 1, "retraced", 100), (1, -1, "held", 101),
                                                (2, 1, "returned", 99)])

    def test_unknown_touch_breaks_chain_without_linking_across_it(self):
        g = defaultdict(Counter)
        study_touches([candle(1000, 1100, 990, 1100), candle(1100, 1200, 1000, 1100),
                       candle(1100, 1200, 1090, 1199)], g)
        self.assertEqual(g[100, "all"]["unknown"], 1)
        self.assertEqual(g[100, "all"]["same"], 0)
        self.assertEqual(g[100, "all"]["unfinished"], 1)
        self.assertEqual(g[100, "ambiguous"]["n"], 1)

    def test_minimum_path_is_shorter_of_two_orders(self):
        for o, c in [(101, 104), (104, 101), (102, 102)]:
            p = candle(o, 108, 98, c)
            self.assertEqual(minimum_path(p), min(108 - o + 10 + c - 98, o - 98 + 10 + 108 - c))

    def test_no_invented_exit_after_gap_or_day_boundary(self):
        rows = [(f"2026-01-05T{t}:00+00:00", 100, 101, 99, 100, 1, 20, 0)
                for t in ("15:40", "15:41", "15:43", "15:44", "15:45")]
        first, second = list(segments(rows))
        self.assertIsNone(first[2])
        self.assertEqual(second[2], 10000)
        self.assertIsNone(mark(first[1], first[2], 0, 1, 1))
        self.assertEqual(mark(second[1], second[2], 0, 1, 1), (0, -30))
