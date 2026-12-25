import unittest
from datetime import datetime, timedelta

from strategies.m1_pullback import Pullback, PullbackBook


def minute(i):
    return datetime(2025, 1, 1) + timedelta(minutes=i)


class PullbackTest(unittest.TestCase):
    def prepare(self, side):
        d = Pullback()
        for i, move in enumerate((4, -1, 1)):
            close = 100 + move * side
            signal = d.update(minute(i), close + 1, close - 1, close, 5 if i == 1 else 20,
                              100, 100 - 3 * side, 1, 10)
            if i != 2:
                self.assertIsNone(signal)
        self.assertEqual(signal.side, side)
        self.assertFalse(signal.confirmed)
        self.assertTrue(signal.quiet)
        return d, signal

    def test_strict_confirmation_and_frozen_levels(self):
        for side in (1, -1):
            d, direct = self.prepare(side)
            price = 100 + side * 2
            self.assertIsNone(d.update(minute(3), price + 1, price - 1, price, 30,
                                       100, 100 - 3 * side, 1, 10))
            price += side * 2
            confirm = d.update(minute(4), price + 1, price - 1, price, 30,
                               100, 100 - 3 * side, 1, 10)
            self.assertEqual(confirm, direct._replace(confirmed=True))

    def test_gap_stop_touch_and_trend_loss_cancel(self):
        for i, low, slow in ((4, 101, 97), (3, 97, 97), (3, 101, 102)):
            d, _ = self.prepare(1)
            self.assertIsNone(d.update(minute(i), 104, low, 103, 20, 100, slow, 1, 10))
            self.assertNotEqual(d.phase, "reclaimed")

    def test_next_open_exit_and_no_reverse(self):
        for side in (1, -1):
            _, signal = self.prepare(side)
            book = PullbackBook(False, True, False)
            book.at_close(minute(2).isoformat(), 100 + side, .2, 100 - 3 * side, signal)
            self.assertEqual(book.side, 0)
            book.on_open(minute(3).isoformat(), 100 + side, .2)
            book.at_close(minute(3).isoformat(), 100, .2, 100, signal._replace(side=-side))
            self.assertEqual(book.side, side)
            self.assertIsNone(book.pending)
            book.on_open(minute(4).isoformat(), 100, .2)
            self.assertAlmostEqual(book.trades[0].exit, 99.95 if side == 1 else 100.25)

    def test_wide_volume_and_early_entry_rejected(self):
        _, signal = self.prepare(1)
        book = PullbackBook(True, True, False)
        book.at_close(minute(2).isoformat(), 101, .2, 97, signal)
        self.assertIsNone(book.pending)
        book.at_close(minute(3).isoformat(), 103, .2, 97, signal._replace(confirmed=True, quiet=False))
        self.assertIsNone(book.pending)
