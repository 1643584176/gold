import unittest

from strategies.m1_risk_study import PlannedBook


class PlannedRiskTest(unittest.TestCase):
    def test_adverse_gap_changes_loss_not_quantity(self):
        for opening in (100, 102):
            book = PlannedBook(1)
            book.plan("2020-01-01T01:00", 100, 0.2, (1, 98), True)
            self.assertAlmostEqual(book.qty, 1 / 2.3)
            book.on_open("2020-01-01T01:01", opening, 0.2)
            book.check_stop("2020-01-01T01:01", opening, opening, 97, 0.2)
            self.assertAlmostEqual(book.results[0][1], 1 / 2.3)
            self.assertAlmostEqual(book.balance, -(opening - 100 + 2.3) / 2.3)
            self.assertAlmostEqual(book.max_dd, -book.balance)

    def test_short_budget_and_cover_do_not_open_a_long(self):
        for fraction in (0.5, 1):
            book = PlannedBook(fraction)
            book.plan("2020-01-01T23:58", 100, 0.2, (-1, 102), True)
            book.on_open("2020-01-01T23:59", 100, 0.2)
            book.plan("2020-01-01T23:59", 98, 0.2, (1, 97), True)
            self.assertIsNone(book.pending)
            self.assertAlmostEqual(book.qty, fraction / 2.1)
            book.on_open("2020-01-02T00:00", 98, 0.2)
            self.assertEqual(book.side, 0)
            self.assertAlmostEqual(book.balance, 1.7 * fraction / 2.1)
            self.assertAlmostEqual(book.results[0][3], (1.5 - 99.95 * 0.05 / 365) * fraction / 2.1)

    def test_cancelled_order_does_not_carry_to_next_signal(self):
        book = PlannedBook(0.5)
        book.plan("2020-01-01T01:00", 100, 0.2, (-1, 102), True)
        book.on_open("2020-01-01T01:02", 100, 0.2)
        self.assertFalse(book.side)
        book.plan("2020-01-01T01:02", 100, 0.2, (1, 99), True)
        self.assertAlmostEqual(book.qty, 1 / 1.3)
