import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_ftmo_acceleration import Acceleration, simulate
from strategies.m1_ftmo_pace import account_windows


START = datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc)


class AccelerationTest(unittest.TestCase):
    def test_complete_daily_windows_skip_partial_account_days(self):
        account = {"begin_utc": "2025-12-31T23:01:00+00:00", "end_utc": "2026-04-02T23:00:00+00:00"}
        trades = [{"exit_utc": "2026-01-01T12:00:00+00:00", "net_usd": "9999"},
                  {"exit_utc": "2026-01-01T23:00:00+00:00", "net_usd": "1000"}]
        self.assertEqual(list(account_windows(account, trades)),
                         [("2026-01-02", 1, 0, 1000, 1000), ("2026-01-03", 0, None, 0, 0)])

    def setup_signal(self):
        detector = Acceleration()
        for i in range(64):
            detector.update(START + timedelta(minutes=i), 100.5, 99.5, 100, 0.2, 0)
        return detector

    def test_mirrored_impulse_and_no_repeat(self):
        for direction in (1, -1):
            detector = self.setup_signal()
            first = START + timedelta(minutes=64)
            price = 100 + 7 * direction
            # An extreme signal candle must not inflate its own volatility baseline.
            self.assertEqual(detector.update(first, 150, 50, price, 0.2, direction)[:2],
                             (direction, direction))
            price = 100 + 55 * direction
            self.assertEqual(detector.update(first + timedelta(minutes=1), price + 1, price - 1,
                                             price, 0.2, direction)[:2], (0, 0))

    def test_rejects_high_spread_and_opposing_trend(self):
        when = START + timedelta(minutes=64)
        self.assertEqual(self.setup_signal().update(when, 108, 100, 107, 0.5, 1)[:2], (1, 0))
        self.assertEqual(self.setup_signal().update(when, 108, 100, 107, 0.2, -1)[:2], (0, 0))

    def test_rejects_chop_and_slowing_price(self):
        detector = self.setup_signal()
        detector.prices[-2] = 94
        self.assertFalse(detector.accelerating(107, 0.2, 1))
        detector.prices[-2] = 100
        detector.prices[0] = 96
        self.assertFalse(detector.accelerating(107, 0.2, 1))

    def test_gap_and_day_change_restart_history(self):
        for when in (START + timedelta(minutes=65), START + timedelta(days=1)):
            detector = self.setup_signal()
            self.assertEqual(detector.update(when, 108, 100, 107, 0.2, 1)[:2], (0, 0))
            self.assertEqual(detector.count, 1)

    def test_fill_at_next_open_and_no_future_close(self):
        def candle(index, price):
            return ((START + timedelta(minutes=index)).isoformat(), price, price + 0.5,
                    price - 0.5, price, 100, 20, 0)

        history = [candle(i, 100) for i in range(180)] + [candle(180, 107)]
        paths = simulate(history, "2026-01-01")
        account = next(p.accounts[0] for p in paths if p.label == "impulse" and not p.stress)
        self.assertEqual(account.book.side, 0)
        self.assertEqual(account.book.pending[0], history[-1][0])
        paths = simulate(history + [candle(181, 109)], "2026-01-01")
        for p in paths:
            b = p.accounts[0].book
            if p.label in ("impulse", "tight", "union", "fast_union", "all_signals"):
                self.assertEqual(b.side, 1)
                self.assertEqual(p.accounts[0].source, "tight" if p.label == "tight" else "impulse")
                self.assertAlmostEqual(b.entry, 109.30 if p.stress else 109.25)
                self.assertEqual(b.opened, candle(181, 109)[0])
            else:
                self.assertFalse(b.side)

    def test_short_breakout_alone_and_simultaneous_signals(self):
        def candle(i, price, width):
            return ((START + timedelta(minutes=i)).isoformat(), price, price + width,
                    price - width, price, 100, 20, 0)

        for previous_high, price, expected in ((110, 102, "fast"), (101, 109, "trend")):
            history = [candle(i, 100, 0.1 if i < 1380 else 1) for i in range(1440)]
            history[-90] = candle(1350, previous_high, 0.1)
            history.append(candle(1440, price, 1))
            accounts = {p.label: p.accounts[0] for p in simulate(history, "2026-01-01") if not p.stress}
            self.assertTrue(accounts["all_signals"].book.pending)
            self.assertEqual(accounts["all_signals"].source, expected)
            self.assertEqual(accounts["fast_union"].source, "impulse" if expected == "trend" else "fast")
            self.assertEqual(bool(accounts["union"].book.pending), expected == "trend")
