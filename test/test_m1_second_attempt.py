import unittest

from strategies.m1_second_attempt import Expansion, Replay, SecondTest


class AttemptTest(unittest.TestCase):
    def test_distinct_tests_and_opposite_outcomes(self):
        for last, expected in ((100, ("fade", -1, 108)), (109, ("push", 1, 98))):
            d = SecondTest(size=2)
            for candle in [(105, 95, 102), (104, 96, 101), (107, 99, 103), (104, 98, 100)]:
                self.assertIsNone(d.update(*candle)[0])
            self.assertEqual(d.update(max(108, last), 99, last)[0], expected)

    def test_two_sided_bar_cancels_setup(self):
        d = SecondTest(size=1)
        d.update(105, 95, 100)
        d.update(103, 93, 97)
        self.assertEqual(d.update(106, 92, 96)[0], None)
        self.assertIsNone(d.watch)

    def test_expansion_uses_nonoverlapping_ranges_in_both_directions(self):
        for side in (1, -1):
            d = Expansion()
            for _ in range(30):
                self.assertFalse(d.update(104, 96, 100, 0.20))
            for step in range(1, 6):
                close = 100 + side * step * 2
                r = d.update(max(close, close - 2 * side), min(close, close - 2 * side), close, 0.20)
                if step < 5:
                    self.assertFalse(r)
            self.assertEqual(r["new_extreme"], ("new_extreme", side, 100))
            self.assertEqual(r["drive"], ("drive", side, 100))
            self.assertFalse(d.update(close + 1, close - 1, close, 0.20))

    def test_previous_peak_can_block_new_extreme(self):
        d = Expansion()
        d.update(140, 95, 100, 0.20)
        for _ in range(34):
            d.update(101, 99, 100, 0.20)
        result = d.update(111, 100, 110, 0.20)
        self.assertEqual(set(result), {"drive"})

    def test_missing_next_open_and_daily_flatten(self):
        def quote(minute, price):
            return (f"2026-12-03T15:{minute}:00+00:00", price, price + 1, price - 1, price, 0.2, 0.2)
        p = Replay("drive", False, "2026-12-03")
        p.process(quote(40, 100), ("drive", 1, 95), (101, 95), False)
        p.process(quote(42, 101), None, (102, 95), False)
        book = p.accounts[-1].book
        self.assertFalse(book.side)
        self.assertIsNone(book.pending)
        p.process(quote(43, 102), ("drive", -1, 106), (106, 95), False)
        p.process(quote(44, 101), ("drive", 1, 94), (106, 95), False)
        self.assertEqual(book.side, -1)
        self.assertIsNone(book.pending)
        p.process(quote(45, 99), None, (106, 95), True)
        self.assertFalse(book.side)
        self.assertEqual(len(book.trades), 1)
        self.assertEqual(p.net, 34)

    def test_lost_level_closes_only_on_next_open(self):
        p = Replay("lost_level", False, "2026-12-03")
        def quote(minute, op, close):
            return (f"2026-12-03T13:{minute}:00+00:00", op, 112, 101, close, 0.20, 0.20)
        p.process(quote(10, 102, 110), ("lost_level", 1, 95, 105), (112, 95), False)
        p.process(quote(11, 110, 104), None, (112, 95), False)
        book = p.accounts[-1].book
        self.assertTrue(p.exit_next)
        self.assertEqual(book.side, 1)
        p.process(quote(12, 106, 108), None, (112, 95), False)
        self.assertFalse(book.side)
        self.assertEqual(book.trades[0].exit, 105.95)
