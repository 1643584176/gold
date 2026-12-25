import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_ftmo_catalog import disjoint
from strategies.m1_ftmo_scalp import ShortSignals, ShortStudy, simulate


START = datetime(2026, 1, 5, 8, tzinfo=timezone.utc)
DAY = START.date().isoformat()


def frame(i, op=100, close=100, high=101, low=99):
    common = ((START + timedelta(minutes=i)).isoformat(), op, high, low, close, 0.20, 0.20, None, False, None)
    return common, DAY, 540 + i, True, 1005, {}, {}, (110, 90), None, 0


def opened(limit=5, side=1, stress=False, mode="scalp"):
    s = ShortStudy("burst", stress, DAY, limit, mode)
    s.advance(frame(0), side, "burst")
    s.advance(frame(1), 0, None)
    return s


class ScalpTest(unittest.TestCase):
    def test_no_fill_on_signal_and_next_open_only(self):
        bars = []
        for i in range(180):
            price = 100 + i / 10
            bars.append(((START + timedelta(minutes=i)).isoformat(), price, price + 0.5,
                         price - 0.5, price, 100, 20, 0))
        bars.append(((START + timedelta(minutes=180)).isoformat(), 118, 122, 118, 122, 100, 20, 0))
        a = simulate(bars, start=DAY)[0].chain.accounts[0]
        self.assertFalse(a.book.side)
        self.assertEqual(a.book.pending[0], bars[-1][0])
        bars.append(((START + timedelta(minutes=181)).isoformat(), 123, 127, 120, 126, 100, 20, 0))
        a = simulate(bars, start=DAY)[0].chain.accounts[0]
        self.assertAlmostEqual(a.book.entry, 123.25)
        weekend = [((datetime.fromisoformat(b[0]) + timedelta(days=5)).isoformat(), *b[1:]) for b in bars]
        self.assertFalse(simulate(weekend, start=DAY)[0].chain.accounts[0].book.side)

    def test_retest_and_reset_after_missing_quote(self):
        for side in (-1, 1):
            d = ShortSignals()
            for i in range(45):
                p = 200 + side * i
                d.update(START + timedelta(minutes=i), p, p + 1, p - 1, p, 0.2)
            d.update(START + timedelta(minutes=45), 200 + side * 43,
                     200 + max(side * 38, side * 44), 200 + min(side * 38, side * 44), 200 + side * 43, 0.2)
            p = 200 + side * 45
            self.assertEqual(d.update(START + timedelta(minutes=46), p - side, p + 1, p - 1, p, 0.2)[1], side)
            self.assertEqual(d.update(START + timedelta(minutes=48), 200, 290, 110, 200 + side * 90, 0.2)[:2],
                             (0, 0))

    def test_time_limit_is_measured_from_entry_and_precedes_bar_extremes(self):
        for limit in (5, 15):
            s = opened(limit)
            for i in range(2, limit + 1):
                s.advance(frame(i), 0, None)
            a = s.chain.accounts[0]
            self.assertTrue(a.book.side)
            s.advance(frame(limit + 1, 101, low=70), -1, "burst")
            self.assertAlmostEqual(a.book.trades[0].exit, 100.95)
            self.assertFalse(a.book.pending)
            self.assertEqual(s.chain.planned_exits[frame(limit + 1)[0][0]], "time_limit")

    def test_profit_requires_close_and_fills_at_next_available_open(self):
        for side in (1, -1):
            s = opened(side=side, stress=True)
            a = s.chain.accounts[0]
            s.advance(frame(2, high=130 if side > 0 else 101, low=70 if side < 0 else 99), 0, None)
            self.assertFalse(s.chain.profit_pending)
            s.advance(frame(3, close=100 + side * 18, high=120 if side > 0 else 101,
                            low=80 if side < 0 else 99), 0, None)
            self.assertTrue(s.chain.profit_pending)
            self.assertFalse(a.settlements)
            s.advance(frame(4, op=100 + side * 12, high=115, low=85), 0, None)
            self.assertAlmostEqual(a.balance, 100228)
            self.assertEqual(s.chain.planned_exits[frame(4)[0][0]], "profit")

    def test_missing_quote_exits_after_deadline_without_backfill(self):
        s = opened()
        s.advance(frame(8, op=97, low=96), 0, None)
        t = s.chain.accounts[0].book.trades[0]
        self.assertEqual(t.exit_utc, frame(8)[0][0])
        self.assertAlmostEqual(t.exit, 96.95)

    def test_weak_review_uses_fifteenth_close_and_only_next_open(self):
        for side in (1, -1):
            s = opened(15, side, mode="weak")
            a = s.chain.accounts[0]
            for i in range(2, 16):
                s.advance(frame(i, close=100 - side), 0, None)
            self.assertFalse(a.book.trades)
            s.advance(frame(16, op=100 + side), 0, None)
            self.assertEqual(a.book.trades[0].exit_utc, frame(16)[0][0])
            self.assertEqual(s.chain.planned_exits[frame(16)[0][0]], "weak_close")

    def test_weak_review_is_once_and_cap_ignores_profit_signal(self):
        for mode in ("weak", "cap"):
            s = opened(15, mode=mode)
            a = s.chain.accounts[0]
            for i in range(2, 16):
                s.advance(frame(i, high=121, close=120), 0, None)
            self.assertFalse(a.book.trades)
            s.advance(frame(16, close=99), 0, None)
            s.advance(frame(17), 0, None)
            self.assertEqual(bool(a.book.side), mode == "weak")

    def test_catalog_counts_non_overlapping_periods(self):
        self.assertEqual(disjoint(["2026-01-15", "2026-01-03", "2026-01-01"], 14), 2)
        self.assertEqual(disjoint([], 7), 0)
