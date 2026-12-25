import unittest

from strategies.m1_handoff import LONDON, NEW_YORK, daily, opening, outcome, signals
from strategies.m1_price_line import Point


def bar(op=100, high=105, low=95, close=100):
    return Point(op, close, 0, high, low)


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.bars = dict.fromkeys(range(60), bar())

    def test_clocks_change_independently(self):
        for day, hours in (("2026-03-02", (8, 13)), ("2026-03-16", (8, 12)),
                           ("2026-04-01", (7, 12))):
            self.assertEqual(tuple(opening(day, tz) // 60 for tz in (LONDON, NEW_YORK)), hours)

    def test_signal_is_unchanged_by_future_quotes(self):
        self.bars[60] = bar(104, 113, 101, 110)
        event = (60, "outside", 1, 105, 10)
        self.assertEqual(list(signals(self.bars, 0, 60)), [event])
        self.bars[61] = bar(111, 118, 108, 114)
        self.bars[62] = bar(114, 115, 104, 106)
        self.assertEqual(list(signals(self.bars, 0, 60)),
                         [event, (62, "retest_held", 1, 105, 10)])
        self.assertEqual(outcome(self.bars, 60, 1, 5), "extend")
        self.assertEqual(outcome(self.bars, 62, 1, 5), "missing")

    def test_downside_retest_and_return_on_boundary(self):
        self.bars[60] = bar(97, 98, 89, 90)
        self.bars[61] = bar(90, 97, 89, 95)
        self.assertEqual(list(signals(self.bars, 0, 60)),
                         [(60, "outside", -1, 95, 10), (61, "retest_lost", -1, 95, 10)])
        self.assertEqual(outcome(self.bars, 60, -1, 5), "reverse")
        self.bars[60] = bar(97, 98, 89, 95)
        self.assertEqual(list(signals(self.bars, 0, 60)), [(60, "returned", -1, 95, 10)])

    def test_no_bridge_over_gap_or_ambiguous_order(self):
        self.bars[60] = bar(100, 110, 90, 101)
        self.assertEqual(list(signals(self.bars, 0, 60)), [(60, "two_sides", 0, 0, 0)])
        self.assertEqual(outcome(self.bars, 59, -1, 5), "both")
        del self.bars[59]
        self.assertEqual(list(signals(self.bars, 0, 60)), [])
        self.assertEqual(outcome(self.bars, 58, 1, 5), "missing")

    def test_timeout_and_cutoff(self):
        self.assertEqual(outcome(self.bars, 29, 1, 6), "timeout")
        rows = [(f"2026-12-03T15:{i}:00+00:00", "10", "11", "9", "10") for i in (44, 45)]
        self.assertEqual(list(daily(rows)), [("2026-12-03", {944: bar(1000, 1100, 900, 1000)})])
