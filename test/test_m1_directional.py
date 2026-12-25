import unittest
from datetime import datetime, timedelta

from strategies.m1_directional import Book, SupportBreak, Swing, Trade, choose_filter, run


class DirectionalTest(unittest.TestCase):
    def setUp(self):
        self.book = Book()

    def bar(self, minute, event=None, signal=False, op=100, high=101, low=99):
        stamp = f"2025-01-01T00:{minute:02d}:00+00:00"
        self.book.on_bar(stamp, op, high, low, op, 0.20, event, signal)
        self.assertFalse(self.book.side and self.book.pending)

    def test_opposite_signals_are_discarded_in_both_directions(self):
        for side in (1, -1):
            self.book = Book()
            self.bar(0, (side, 100 - side * 3), True)
            self.bar(1, (-side, 100 + side * 3), True)
            self.assertEqual(self.book.side, side)
            self.assertEqual(self.book.blocked, 1)
            self.bar(2, high=104, low=96)
            self.bar(3)
            self.assertEqual(self.book.side, 0)
            self.assertEqual(len(self.book.trades), 1)

    def test_reverse_only_after_flat_and_next_open(self):
        self.bar(0, (1, 98), True)
        self.bar(1, (-1, 102), True, low=97)
        self.assertEqual(self.book.side, 0)
        self.bar(2)
        self.assertEqual(self.book.side, -1)
        self.bar(3, op=104, high=105)
        first, second = self.book.trades
        self.assertLess(first.exit_utc, second.entry_utc)
        self.assertAlmostEqual(second.entry, 99.95)
        self.assertAlmostEqual(second.exit, 104.25)

    def test_short_trail_applies_next_bar_and_uses_ask(self):
        self.bar(0, (-1, 105), True)
        self.bar(1, (-1, 102), high=103)
        self.assertEqual(self.book.side, -1)
        self.bar(2, high=101.9)
        self.assertAlmostEqual(self.book.trades[0].exit, 102.05)

    def test_missing_next_minute_cancels_order(self):
        self.bar(0, (-1, 105), True)
        self.bar(2)
        self.assertEqual(self.book.side, 0)
        self.assertIsNone(self.book.pending)

    def test_short_reclaims_previous_high(self):
        swing = Swing(20)
        for price in (105, 100, 110, 102, 111, 109):
            event = swing.update(price, None)
        self.assertEqual(event[0], -1)
        self.assertTrue(swing.reclaimed(-1, 109))
        self.assertFalse(swing.reclaimed(-1, 110))

    def test_first_break_only_and_cancel_on_low(self):
        watch = SupportBreak()
        points = [94, 110, 98, 105]
        self.assertIsNone(watch.update((-1, 106), points, 98, True))
        self.assertEqual(watch.update(None, points, 97, True), (-1, 106))
        self.assertIsNone(watch.update(None, points, 96, True))
        self.assertIsNone(watch.update((-1, 106), points, 97, False))
        self.assertIsNone(watch.update(None, points, 96, True))
        watch.update((-1, 106), points, 101, True)
        self.assertIsNone(watch.update((1, 95), points, 97, True))
        self.assertIsNone(watch.update((-1, 112), [94, 110, 98, 111], 97, True))

    def test_cover_at_next_ask_open_without_taking_blocked_long(self):
        self.book = Book(cover_on_low=True)
        self.bar(0, (-1, 105), True)
        self.bar(1, (1, 98), True)
        self.assertTrue(self.book.cover_pending)
        self.assertEqual(self.book.blocked, 1)
        self.bar(2, op=99, high=110)
        self.assertAlmostEqual(self.book.trades[0].exit, 99.25)
        self.assertEqual(self.book.side, 0)
        self.assertIsNone(self.book.pending)

    def test_stop_precedes_low_confirmation(self):
        self.book = Book(cover_on_low=True)
        self.bar(0, (-1, 101), True)
        self.bar(1, (1, 98))
        self.assertAlmostEqual(self.book.trades[0].exit, 101.05)
        self.assertFalse(self.book.cover_pending)

    def test_year_selection_excludes_future_and_open_cross_year_trades(self):
        book = Book()
        closed = Trade("2019", "short", "2019", 100, 102, "2019", 102, 98, 2, 1)
        book.trades = [closed] * 29 + [closed._replace(exit_utc="2020")] * 50
        self.assertEqual(choose_filter({"volume": book}, 2020), "skip")
        book.trades.append(closed)
        self.assertEqual(choose_filter({"volume": book}, 2020), "volume")
        self.assertEqual(choose_filter({"volume": book}, 2026), "skip")

    def test_stream_prefix_and_fill_ignore_unfinished_bar_data(self):
        start = datetime(2011, 1, 1)

        def row(i, price, spread=20):
            stamp = (start + timedelta(minutes=i)).isoformat()
            return stamp, price, price, price, price, 10, spread, 0

        bars = [row(i, 90) for i in range(28800)]
        for price in (110, 100, 105, 99.95):
            bars.append(row(len(bars), price))
        self.assertIsNone(run(bars)["breakdown"].pending)
        bars.append(row(len(bars), 101, 40))
        pending = run(bars)["breakdown"]
        self.assertTrue(pending.pending)
        self.assertFalse(pending.side)
        opening = row(len(bars), 101, 999)
        filled = run(bars + [opening])["breakdown"]
        self.assertAlmostEqual(filled.entry, 101.45)
        # Change the fill minute's closing data including the minimum spread.
        changed = (opening[0], 101, 120, 98, 110, 1000, 5, 0)
        closed = run(bars + [changed])["breakdown"]
        self.assertEqual(closed.trades[0].entry, filled.entry)
        longer = run(bars + [changed, row(len(bars) + 1, 150)])["breakdown"]
        self.assertEqual(closed.trades, longer.trades)

    def test_new_pivot_stop_cannot_hit_retroactively(self):
        self.bar(0, (1, 95), True)
        self.bar(1, (1, 99.5), low=97)
        self.assertEqual(self.book.side, 1)
        self.bar(2, low=99)
        self.assertAlmostEqual(self.book.trades[0].exit, 99.45)
