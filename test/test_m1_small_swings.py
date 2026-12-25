import unittest

from strategies.m1_small_swings import SmallSwingBook


def stamp(i):
    return f"2026-01-01T00:{i:02d}:00+00:00"


class SmallSwingTest(unittest.TestCase):
    def test_close_confirmation_then_next_open_in_both_directions(self):
        for side in (1, -1):
            book = SmallSwingBook(5)
            book.plan(stamp(0), 100, 0.2, (side, 100 - side * 5), True)
            book.on_open(stamp(1), 100, 0.2)
            book.swing.rising = side == 1
            book.at_close(stamp(1), 100, 0.2, 0.001, 100)
            book.at_close(stamp(2), 100 - side, 0.2, 0.001, 100)
            self.assertEqual(book.side, side)
            self.assertIsNone(book.pending)
            self.assertEqual(book.exit_signal, stamp(2))
            book.on_open(stamp(3), 100, 0.2)
            self.assertEqual(book.side, 0)
            self.assertAlmostEqual(book.trades[0].exit, 99.95 if side == 1 else 100.25)

    def test_initial_stop_precedes_closing_signal(self):
        book = SmallSwingBook(3)
        book.plan(stamp(0), 100, 0.2, (1, 98), True)
        book.on_open(stamp(1), 100, 0.2)
        book.check_stop(stamp(1), 100, 101, 97, 0.2)
        book.at_close(stamp(1), 99, 0.2, 0.001, 100)
        self.assertEqual(book.exit_signals, [""])
        self.assertAlmostEqual(book.trades[0].exit, 97.95)
