import unittest
from datetime import datetime, timedelta

from strategies.m1_continuation import ContinuationBook, Detector, Point, Setup


def stamp(i):
    return (datetime(2020, 1, 1) + timedelta(minutes=i)).isoformat()


def detect(prices):
    detector = Detector()
    return [detector.update(i, stamp(i), p, 10, None)[1] for i, p in enumerate(prices)]


class ContinuationTest(unittest.TestCase):
    def test_signal_after_confirmation_and_strict_break_only_once(self):
        signals = detect([105, 100, 110, 106, 107, 110, 111, 112])
        self.assertEqual([i for i, x in enumerate(signals) if x], [6])
        signal = signals[6]
        self.assertEqual((signal.a.price, signal.b.price, signal.c.price), (100, 110, 106))
        self.assertEqual(signal.confirmed, stamp(4))
        self.assertEqual(signal.side, 1)

    def test_lower_high_short_and_invalidation(self):
        self.assertEqual(detect([110, 100, 104, 103, 99])[-1].side, -1)
        self.assertFalse(any(detect([105, 100, 110, 99, 111])))
        # 98 confirms a lower high and breaks 106. The old long cannot fire at 111.
        reversal = detect([105, 100, 110, 106, 107, 98, 111])
        self.assertEqual(reversal[5].side, -1)
        self.assertIsNone(reversal[6])

    def test_metrics_use_differences_between_extremes(self):
        setup = Setup(1, 104, stamp(8), Point(1, stamp(1), 100, 40, 900),
                      Point(3, stamp(3), 110, 50, 1000), Point(7, stamp(7), 105, 60, 1080))
        self.assertTrue(all(setup.filters().values()))
        self.assertFalse(setup._replace(c=setup.c._replace(ticks=1200)).filters()["quiet"])

    def test_short_trails_only_after_confirmed_high(self):
        signal = detect([110, 100, 104, 103, 99])[-1]
        book = ContinuationBook()
        book.at_close(stamp(4), 99, 0.2, None, signal)
        self.assertEqual(book.side, 0)
        book.on_open(stamp(5), 99, 0.2)
        book.at_close(stamp(5), 98, 0.2, (1, 97), None)
        self.assertFalse(book.cover_pending)
        book.at_close(stamp(6), 98, 0.2, (-1, 101), None)
        self.assertAlmostEqual(book.stop, 101.2)
        book.at_close(stamp(7), 99, 0.2, (-1, 102), None)
        self.assertAlmostEqual(book.stop, 101.2)
