import unittest

from strategies.m1_short_exits import ShortExitBook


def stamp(n):
    return f"2025-01-01T00:{n:02d}:00+00:00"


def open_short(mode):
    book = ShortExitBook(mode)
    book.plan(stamp(0), 99, 0.2, (-1, 105), True)
    book.short_levels = (100, 102, 0.5)
    book.on_open(stamp(1), 99, 0.2)
    return book


class ShortExitTest(unittest.TestCase):
    def test_close_above_level_required_and_next_ask_used(self):
        for mode, level in (("support", 100), ("buffer", 100.5), ("high", 102)):
            with self.subTest(mode=mode):
                book = open_short(mode)
                book.check_stop(stamp(1), 99, 103, 98, 0.2)
                book.plan(stamp(1), level, 0.2, None, False)
                self.assertFalse(book.cover_pending)
                book.plan(stamp(2), level + 0.01, 0.4, None, False)
                self.assertEqual(book.side, -1)
                self.assertFalse(book.trades)
                book.on_open(stamp(3), 104, 0.4)
                self.assertAlmostEqual(book.trades[0].exit, 104.45)
                self.assertEqual(book.exit_signals[0][-2:], (stamp(2), mode))
                self.assertIsNone(book.short_levels)

    def test_original_holds_and_stop_has_priority(self):
        book = open_short("original")
        book.plan(stamp(1), 103, 0.2, None, False)
        self.assertFalse(book.cover_pending)
        book = open_short("support")
        book.check_stop(stamp(1), 99, 105, 98, 0.2)
        book.plan(stamp(1), 103, 0.2, None, False)
        self.assertFalse(book.cover_pending)
        self.assertEqual(book.exit_signals[0][-1], "stop")

    def test_confirmed_low_precedes_early_exit_and_blocks_long(self):
        book = open_short("support")
        book.plan(stamp(1), 101, 0.2, (1, 98), True)
        self.assertIsNone(book.pending)
        self.assertEqual(book.blocked, 1)
        book.on_open(stamp(2), 100, 0.2)
        self.assertEqual(book.side, 0)
        self.assertEqual(book.exit_signals[0][-1], "confirmed_low")
