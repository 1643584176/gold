import unittest
from datetime import datetime, timedelta

from strategies.m1_exit_study import ExitBook, observe_recovery


def stamp(n):
    return (datetime(2025, 1, 1) + timedelta(minutes=n)).isoformat()


class ExitStudyTest(unittest.TestCase):
    def test_new_stop_not_retroactive_and_gap_can_lose(self):
        book = ExitBook(1)
        book.plan(stamp(0), 100, 0.2, (1, 98), True)
        book.on_open(stamp(1), 100, 0.2)
        book.check_stop(stamp(1), 100, 104, 99, 0.2)
        book.plan(stamp(1), 103, 0.2, None, False)
        self.assertEqual(book.armed, stamp(1))
        self.assertAlmostEqual(book.stop, 100.30)
        book.check_stop(stamp(2), 99, 100, 98, 0.2)
        self.assertLess(book.balance, 0)
        self.assertEqual(book.paths[0][-1], "breakeven_stop")

    def test_short_uses_half_budget_and_ask(self):
        book = ExitBook(1)
        book.plan(stamp(0), 100, 0.2, (-1, 102), True)
        book.on_open(stamp(1), 100, 0.2)
        book.plan(stamp(1), 97, 0.2, None, False)
        self.assertFalse(book.armed)
        book.plan(stamp(2), 95, 0.2, None, False)
        self.assertAlmostEqual(book.stop, 99.9)
        book.check_stop(stamp(3), 99, 99.8, 98, 0.2)
        self.assertAlmostEqual(book.balance, 0)

    def test_better_stop_is_not_lowered(self):
        book = ExitBook(1)
        book.plan(stamp(0), 100, 0.2, (1, 98), True)
        book.on_open(stamp(1), 100, 0.2)
        book.plan(stamp(1), 104, 0.2, (1, 102), False)
        self.assertEqual(book.stop, 102)
        self.assertFalse(book.armed)

    def test_recovery_requires_complete_window_and_excludes_exit_bar(self):
        for missing, price, expected in ((8, 101, "incomplete"), (-1, 101, "yes"), (-1, 99, "no")):
            book = ExitBook()
            observations = {}
            bars = [(stamp(i), 100, 104, 97, 105 if i == 1 else price, 10, 20, 0)
                    for i in range(1, 62) if i != missing]
            book.plan(stamp(0), 100, 0.2, (1, 98), True)
            for bar in observe_recovery(bars, book, observations):
                if bar[0] == stamp(1):
                    book.on_open(stamp(1), 100, 0.2)
                    book.check_stop(stamp(1), 100, 104, 97, 0.2)
            self.assertEqual(observations[0], expected)
