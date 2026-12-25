import unittest
from datetime import datetime, timedelta

from strategies.m1_failed_breaks import Attempt, Detector, FadeBook


def time_at(i):
    return (datetime(2024, 1, 2) + timedelta(minutes=i)).isoformat()


class FailedBreakTest(unittest.TestCase):
    def warm(self):
        detector = Detector(15)
        for i in range(60):
            high, low = (110, 90) if i < 45 else (102, 98)
            detector.update(i, time_at(i), high, low, 100, 10)
        return detector

    def test_return_waits_for_close_and_freezes_original_high(self):
        d = self.warm()
        self.assertFalse(d.update(60, time_at(60), 103, 101, 102.5, 20))
        self.assertFalse(d.update(61, time_at(61), 103.5, 102, 102.2, 10))
        a = d.update(62, time_at(62), 102.5, 101, 101.5, 10)["return"]
        self.assertEqual((a.side, a.upper, a.lower, a.extreme), (-1, 102, 98, 103.5))

    def test_double_requires_new_pierce_and_prior_attempt_is_immutable(self):
        d = self.warm()
        first = d.update(60, time_at(60), 99, 97, 98.5, 20)
        self.assertEqual(list(first), ["wick"])
        self.assertFalse(d.update(61, time_at(61), 99, 98.1, 98.7, 10))
        second = d.update(62, time_at(62), 99, 96, 98.8, 10)["double"]
        self.assertEqual(second.extreme, 96)
        self.assertEqual(first["wick"].extreme, 97)

    def test_midpoint_gap_and_two_sided_bar_invalidate_setup(self):
        for i, high, low, close in [(61, 103, 100, 100), (62, 102, 101, 101), (61, 103, 97, 101)]:
            d = self.warm()
            d.update(60, time_at(60), 103, 101, 102.5, 20)
            self.assertFalse(d.update(61, time_at(i), high, low, close, 10))
            self.assertIsNone(d.first)

    def test_gap_through_target_skips_entry_and_dual_touch_stops_first(self):
        a = Attempt(time_at(60), 1, 102, 98, 97)
        for op in (100, 98):
            book = FadeBook()
            book.at_close(time_at(60), 98.5, 0.2, a)
            book.execute(time_at(61), op, 101, 96, 0.2)
            self.assertFalse(book.side)
            if op == 100:
                self.assertFalse(book.trades)
            else:
                self.assertEqual(book.details[0][-1], "stop")
                self.assertAlmostEqual(book.trades[0].exit, 96.55)

    def test_short_target_uses_ask(self):
        book = FadeBook()
        book.at_close(time_at(60), 101, 0.2, Attempt(time_at(60), -1, 102, 98, 103))
        book.execute(time_at(61), 101, 102, 99.9, 0.2)
        self.assertEqual(book.side, -1)
        book.execute(time_at(62), 100, 101, 99.7, 0.2)
        self.assertAlmostEqual(book.trades[0].exit, 100.05)
