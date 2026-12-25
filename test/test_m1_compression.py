import unittest
from datetime import datetime, timedelta

from strategies.m1_compression import Breakout, Channel, ChannelBook


def stamp(i):
    return (datetime(2020, 1, 1) + timedelta(minutes=i)).isoformat()


class CompressionTest(unittest.TestCase):
    def warm_detector(self):
        detector = Breakout(15)
        for i in range(60):
            high, low = (105, 95) if i < 45 else (101, 99)
            self.assertIsNone(detector.update(i, stamp(i), high, low, 100, 10))
        return detector

    def test_prior_bounds_exclude_signal_and_consecutive_breaks(self):
        detector = self.warm_detector()
        signal = detector.update(60, stamp(60), 106, 98, 102, 20)
        self.assertEqual(signal, (1, 101, 99, 0.2, 2))
        self.assertIsNone(detector.update(61, stamp(61), 108, 102, 107, 20))

    def test_gap_and_equal_boundary_are_not_breaks(self):
        self.assertIsNone(self.warm_detector().update(60, stamp(61), 104, 99, 102, 20))
        self.assertIsNone(self.warm_detector().update(60, stamp(60), 104, 99, 101, 20))

    def test_rolling_extremes_expire(self):
        channel = Channel(2)
        for i, high, low in [(0, 108, 91), (1, 102, 99), (2, 101, 97)]:
            channel.add(i, high, low)
        self.assertEqual(channel.bounds(), (102, 97))

    def test_confirmed_short_and_lagged_trailing_stop(self):
        book = ChannelBook(True, True)
        book.at_close(stamp(60), 98, 0.2, (-1, 101, 99, 0.3, 1.5), (101, 98))
        self.assertIsNone(book.pending)
        book.at_close(stamp(61), 98, 0.2, (-1, 101, 99, 0.3, 2), (101, 98))
        self.assertFalse(book.side)
        book.on_open(stamp(62), 98, 0.2)
        self.assertAlmostEqual(book.stop, 101.2)
        book.check_stop(stamp(62), 98, 100, 96, 0.2)
        book.at_close(stamp(62), 97, 0.2, (1, 96, 95, 0.2, 2), (100, 96))
        self.assertEqual(book.side, -1)
        self.assertIsNone(book.pending)
        self.assertAlmostEqual(book.stop, 100.2)
        book.check_stop(stamp(63), 101, 103, 98, 0.2)
        self.assertAlmostEqual(book.trades[0].exit, 101.25)
