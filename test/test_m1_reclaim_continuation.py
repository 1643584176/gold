import unittest

from strategies.m1_continuation import Point, Setup
from strategies.m1_reclaim_continuation import HybridBook


def stamp(n):
    return f"2025-01-01T00:{n:02d}:00+00:00"


class HybridTest(unittest.TestCase):
    def setUp(self):
        self.book = HybridBook()
        self.short = Setup(-1, 104, stamp(4), Point(0, stamp(0), 110, 0, 0),
                           Point(1, stamp(1), 100, 10, 50), Point(3, stamp(3), 103, 15, 80))

    def test_long_blocks_short_and_never_replays_it(self):
        b = self.book
        b.decide(stamp(4), 100, 0.2, (1, 96), True, None)
        b.on_open(stamp(5), 100, 0.2)
        b.decide(stamp(6), 99, 0.2, None, False, self.short)
        self.assertEqual(b.conflicts, [(stamp(6), "short", stamp(5))])
        self.assertEqual(b.side, 1)
        self.assertIsNone(b.pending)
        b.check_stop(stamp(7), 98, 100, 95, 0.2)
        b.on_open(stamp(8), 95, 0.2)
        self.assertEqual(b.side, 0)

    def test_short_blocks_long_and_only_trails_on_high(self):
        b = self.book
        b.decide(stamp(4), 99, 0.2, None, False, self.short)
        b.on_open(stamp(5), 99, 0.2)
        b.decide(stamp(6), 100, 0.2, (1, 97), True, None)
        self.assertFalse(b.cover_pending)
        self.assertIsNone(b.pending)
        self.assertEqual(b.conflicts, [(stamp(6), "long", stamp(5))])
        self.assertAlmostEqual(b.stop, 104.2)
        b.decide(stamp(7), 98, 0.2, (-1, 102), False, None)
        self.assertAlmostEqual(b.stop, 102.2)
        b.check_stop(stamp(8), 103, 104, 101, 0.2)
        self.assertAlmostEqual(b.trades[0].exit, 103.25)
        b.decide(stamp(8), 103, 0.2, (1, 97), True, None)
        self.assertEqual(b.side, 0)
        b.on_open(stamp(9), 103, 0.2)
        self.assertEqual(b.side, 1)
