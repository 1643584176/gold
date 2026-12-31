import unittest

import numpy as np

from strategies.m1_execution import order
from strategies.m1_fresh_side import build, levels, next_move, scan
from strategies.m1_fresh_side_review import origin
from strategies.m1_market import Day, QuoteBlock, prefix


def sample(values, gap=None):
    c = 200000+np.asarray(values+[0], dtype=np.int64)
    op = np.r_[c[0], c[:-1]]
    stamps = [f"2025-10-14T06:{i:02}:00+00:00" for i in range(len(c))]
    times = np.arange(len(c))+360
    if gap is not None:
        times[gap:] += 3
    q = QuoteBlock(stamps, op, np.maximum(op, c)+1, np.minimum(op, c)-1, c, np.full(len(c), 20))
    return Day("2025-10-14", q, times, len(c)-1, stamps[-1])


class FreshSideTest(unittest.TestCase):
    def test_first_confirmed_extreme_and_touch_are_not_signals(self):
        self.assertEqual(list(levels([0, 10, 11, 21, 10, 21], 10)), [])
        self.assertEqual(list(levels([0, 10, 11, 21, 10, 21, 22], 10)), [(6, 1, 3, 4)])

    def test_update_both_directions_on_closed_quotes(self):
        for s in (1, -1):
            day = sample([800, 900]+[s*v for v in (0, 20, 8, 24, 16, 7, 3)])
            a, b = scan(prefix(day, 6), 1, 10)
            self.assertEqual((a["side"], a["bar"], b["pivot"]), (s, 5, 3))
            self.assertIsNone(scan(prefix(day, 7), 1, 10)[1])
            self.assertEqual(scan(day, 1, 10)[0], a)
            self.assertEqual(scan(day, 1, 10)[1]["side"], -s)

    def test_gap_and_stopped_bar_cannot_supply_extremes(self):
        day = sample([0, 20, 8, 25, 4, 3])
        self.assertEqual(scan(day, 2, 10), (None, None))
        day = sample([0, 0, 20, 8, 25, 4], gap=4)
        self.assertEqual(scan(day, 0, 10), (None, None))

    def test_a_new_long_can_follow_a_short_without_an_original_retry(self):
        day = sample([0, 0, 1200, 0, 20, 8, 25, 33, 40])
        first = order(day, 1, -1)
        paths, event = build(day, (first,), 10, [])
        self.assertEqual(first[4], 2)
        self.assertEqual(event["new"], day.q.stamps[7])
        self.assertEqual(paths["fresh"][1][:2], (7, 1))
        self.assertEqual(paths["carry"][1][:2], (7, -1))
        self.assertEqual(paths["refresh"], (first,))

    def test_no_open_at_cutoff(self):
        day = sample([0, 0, 1200, 0, 20, 8, 25])
        paths, event = build(day, (order(day, 1, -1),), 10, [])
        self.assertTrue(event["no_open"])
        self.assertEqual(len(paths["fresh"]), 1)

    def test_fresh_move_uses_only_the_previous_close(self):
        for sign in (1, -1):
            values = [sign*5*i for i in range(140)]
            day = sample(values)
            move = next_move(day, 118)
            self.assertEqual(move[:2], (120, sign))
            self.assertEqual(next_move(prefix(day, 120), 118), move)
            self.assertIsNone(next_move(day, 119))
            self.assertIsNone(next_move(day, 121))

    def test_gap_prevents_a_new_momentum_fill(self):
        self.assertIsNone(next_move(sample(list(range(0, 700, 5)), gap=91), 118))

    def test_post_exit_contribution_excludes_the_stopped_candle(self):
        for sign in (1, -1):
            day = sample([sign*5*i for i in range(140)])
            view = prefix(day, 120)
            self.assertEqual(origin(view, 8, sign)["group"], "enough")
            self.assertEqual(origin(view, 100, sign)["group"], "partial")
            day.q.op[101] = 200000+sign*600
            part = origin(view, 100, sign)
            self.assertEqual((part["group"], part["old"], part["new"]), ("opposed", 600, -5))
