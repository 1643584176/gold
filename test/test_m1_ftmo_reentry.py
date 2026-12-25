import unittest
from types import SimpleNamespace

from strategies.m1_ftmo_reentry import Pullback, Variant, tighten


def minute(i, op=3000, close=3000, gap=30, buy=False, breakout=0):
    return (f"2026-01-05T10:{i:02d}:00+00:00", op, max(op, close), min(op, close), close,
            0.2, 0.2, (1, 2980) if buy else None, buy, None, breakout, (3010, 2990), gap)


class ReentryTest(unittest.TestCase):
    def test_pullback_needs_a_later_break_in_either_direction(self):
        for side in (1, -1):
            p = Pullback()
            p.fast, p.mid, p.slow = 100 + 5 * side, 100, 100 - 5 * side
            for i in range(60):
                p.update(i, 107, 93, 100 + 6 * side)
            self.assertEqual(p.update(60, 106, 94, 100 + 3 * side), 0)
            self.assertEqual(p.armed, side)
            self.assertEqual(p.update(61, 109, 91, 100 + 8 * side), side)
            self.assertEqual(p.update(62, 111, 89, 100 + 10 * side), 0)

    def test_deep_pullback_cancels_setup(self):
        p = Pullback()
        p.fast, p.mid, p.slow = 105, 100, 95
        for i in range(61):
            p.update(i, 104, 102, 103)
        self.assertEqual(p.armed, 1)
        p.update(61, 104, 98, 99)
        self.assertEqual(p.armed, 0)
        self.assertEqual(p.update(62, 109, 99, 108), 0)

    def test_entry_priority_and_no_queued_reversal(self):
        p = Variant("both")
        p.process(minute(0, gap=15), 1)
        a = p.accounts[-1]
        self.assertIsNone(a.book.pending)
        p.process(minute(1, buy=True), -1)
        self.assertEqual(a.source, "hybrid")
        p.process(minute(2), -1)
        self.assertEqual(a.book.side, 1)
        self.assertIsNone(a.book.pending)
        other = Variant("both")
        other.process(minute(0, breakout=1), -1)
        self.assertEqual(other.accounts[-1].source, "breakout")

    def test_long_trail_applies_only_after_close(self):
        p = Variant("both")
        p.process(minute(0), 1)
        a = p.accounts[-1]
        self.assertEqual(a.source, "pullback")
        self.assertEqual(a.book.side, 0)
        p.process(minute(1, close=3021), 0)
        self.assertEqual(a.book.side, 1)
        self.assertEqual(a.book.stop, 3010.625)
        p.process(minute(2, op=3021, close=3001), 0)
        self.assertEqual(a.book.side, 0)
        self.assertAlmostEqual(a.book.trades[0].exit, 3010.575)
        self.assertEqual(a.sources, ["pullback"])

    def test_short_uses_ask_and_tighter_stop_wins(self):
        b = SimpleNamespace(side=-1, entry=3000, risk=10, stop=3010)
        tighten(b, 2979.9, 0.2)
        self.assertEqual(b.stop, 3010)
        tighten(b, 2979.8, 0.2)
        self.assertEqual(b.stop, 2990)
        b.stop = 2980
        tighten(b, 2970, 0.2)
        self.assertEqual(b.stop, 2980)

    def test_target_exit_never_recycles_same_bar(self):
        p = Variant("both")
        p.process(minute(0), 1)
        p.process(minute(1, close=4010), 0)
        p.process(minute(2, op=4001, close=4001), -1)
        self.assertEqual(p.accounts[0].status, "target_reached")
        self.assertIsNone(p.accounts[0].book.pending)
        p.process(minute(3), 0)
        self.assertEqual(p.accounts[1].balance, 100000)
        self.assertEqual(p.accounts[1].book.side, 0)
