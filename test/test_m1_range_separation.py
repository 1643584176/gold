import unittest
from itertools import permutations

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_range_separation import bounds, describe, events, observations, passage


def example():
    low = np.array([100, 110, 150, 160, 201, 210, 90, 100])
    high = np.array([140, 125, 200, 180, 260, 370, 220, 130])
    close = np.array([120, 118, 185, 170, 230, 350, 95, 105])
    op = np.array([101, 115, 160, 175, 220, 230, 200, 110])
    q = QuoteBlock([str(i) for i in range(8)], op, high, low, close, np.full(8, 20))
    return Day("2025-01-01", q, np.arange(8), 7, "7")


class SeparationTest(unittest.TestCase):
    def test_inside_bars_keep_the_anchor_until_a_range_leaves(self):
        day = example()
        signal = (0, 2, 5, 1, 110)
        self.assertEqual(list(events(prefix(day, 5))), [signal])
        self.assertEqual(next(events(day)), signal)
        day.q.op[5] = 300
        self.assertEqual(next(events(day)), signal)
        self.assertEqual(list(events(prefix(day, 4))), [])

    def test_exact_break_even_and_missing_quotes_are_excluded(self):
        day = example()
        day.q.low[4] = 200
        self.assertFalse(any(v[2] == 5 for v in events(day)))
        for gap in (2, 4, 5):
            day = example()
            day.times[gap:] += 1
            self.assertFalse(any(v[2] == 5 for v in events(day)))

    def test_down_separation_pays_last_spread(self):
        day = example()
        day.q.low[:5] = [500, 510, 440, 450, 390]
        day.q.high[:5] = [540, 530, 490, 470, 439]
        day.q.close[:5] = [515, 512, 460, 465, 399]
        self.assertEqual(next(events(day)), (0, 2, 5, -1, 116))
        day.q.spread[4] += 1
        self.assertFalse(any(v[2] == 5 for v in events(day)))

    def test_first_passage_does_not_jump_a_gap_or_use_liquidation_close(self):
        day = example()
        self.assertEqual(passage(day, 5, 120), (5, 1))
        self.assertEqual(passage(day, 5, 130), (6, -1))
        self.assertEqual(passage(day, 5, 150), (6, 0))
        day.times[6:] += 1
        self.assertEqual(passage(day, 5, 130), (5, 0))

    def test_within_day_shuffle_includes_unresolved_and_matches_permutations(self):
        signs, labels = (1, 1, -1, 1), (1, -1, -1, 0)
        shuffled = [sum(s == d for s, d in zip(v, labels)) for v in permutations(signs)]
        stats = describe(list(zip(signs, labels)))
        self.assertEqual(stats["resolved"], 3)
        self.assertEqual(stats["shuffled"], sum(shuffled)/len(shuffled))
        self.assertEqual(describe([])["shuffled"], 0)

    def test_empty_day_keeps_zero_and_the_control_is_reproducible(self):
        day = example()
        signals = list(events(day))
        self.assertEqual(bounds(day, signals), bounds(day, signals))
        self.assertEqual(set(bounds(day, []).values()), {0})
        self.assertEqual(observations(day, signals)[1]["events"], len(signals))
