import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace

from strategies.m1_ftmo import PRAGUE
from strategies.m1_ftmo_pace import windows
from strategies.m1_ftmo_speed import Confirmation, SpeedPath, milestones


START = datetime(2026, 1, 5, 12, tzinfo=PRAGUE)


def bar(i, buy=False, op=3000, close=3000):
    stamp = f"2026-01-05T11:{i:02d}:00+00:00"
    return (stamp, op, max(op, close), min(op, close), close, 0.2, 0.2,
            (1, 2960) if buy else None, buy, None, 0, (3040, 2960), 100)


def step(path, current, extra, trail=(3010, 2990), ready=True):
    path.advance(current, "2026-01-05", 720, ready, 1005, extra, trail)
    return path.accounts[-1]


class SpeedTest(unittest.TestCase):
    def test_frozen_level_second_close_and_next_open(self):
        c = Confirmation()
        p = SpeedPath("mixed", False, "2026-01-01")
        first, _ = c.update(START, 3005, 2999, 3002, 3, 1, (3000, 2980))
        a = step(p, bar(0, close=3002), first)
        self.assertIsNone(a.book.pending)
        second, _ = c.update(START + timedelta(minutes=1), 3003, 2999, 3001, 2, 0, (3005, 2980))
        step(p, bar(1, close=3001), second)
        self.assertEqual(a.book.pending, (bar(1)[0], 1, 2990))
        self.assertEqual(a.book.side, 0)
        step(p, bar(2, op=3003, close=3002), 0, ready=False)
        self.assertEqual(a.book.entry, 3003.25)
        self.assertEqual(a.source, "confirmed_trend")

    def test_confirmation_expires_on_gap_failed_close_or_reset(self):
        for delay, close in ((2, 98), (1, 99), (1, 101), (1441, 98)):
            c = Confirmation()
            c.update(START, 100, 97, 98, 2, -1, (102, 99))
            sign, _ = c.update(START + timedelta(minutes=delay), 101, 97, close, 1, 0, None)
            self.assertEqual(sign, 0)
            self.assertIsNone(c.watch)

    def test_direction_uses_weighted_session_price_and_resets(self):
        c = Confirmation()
        for i in range(30):
            _, trend = c.update(START + timedelta(minutes=i), 100, 100, 100, 2, 0, None)
            self.assertEqual(trend, 0)
        _, trend = c.update(START + timedelta(minutes=30), 103, 103, 103, 60, 0, None)
        self.assertEqual(trend, 1)
        self.assertEqual(c.means[-1], 101.5)
        _, trend = c.update(START + timedelta(days=1), 95, 95, 95, 0, 0, None)
        self.assertEqual(trend, 0)
        self.assertIsNone(c.means[-1])

    def test_combined_preserves_primary_entry_and_own_stop(self):
        p = SpeedPath("mixed", False, "2026-01-01")
        a = step(p, bar(0, buy=True), -1)
        self.assertEqual(a.source, "hybrid")
        step(p, bar(1), -1)
        self.assertEqual((a.book.side, a.book.stop), (1, 2960))
        self.assertIsNone(a.book.pending)

    def test_confirmed_short_tightens_only_after_close(self):
        p = SpeedPath("mixed", False, "2026-01-01")
        a = step(p, bar(0), -1)
        step(p, bar(1), 0, (3005, 2985))
        self.assertEqual(a.book.stop, 3005.2)
        step(p, bar(2, op=3006, close=3005), 0)
        self.assertEqual(a.book.side, 0)
        self.assertAlmostEqual(a.book.trades[0].exit, 3006.25)

    def test_milestones_ignore_unrealized_and_preserve_first_hit(self):
        a = SimpleNamespace(begin=bar(0)[0], equity=120000, settlements=[101000, 100900, 105100, 102000],
                            book=SimpleNamespace(trades=[SimpleNamespace(exit_utc=bar(i)[0]) for i in range(1, 5)]))
        self.assertEqual(milestones(a), (1, 3, None, 105100, 3100, 3100))

    def test_direct_supplement_uses_short_trail_and_own_source(self):
        p = SpeedPath("mixed_direct", False, "2026-01-01")
        a = step(p, bar(0), 1)
        step(p, bar(1), 0, (3010, 2998))
        self.assertEqual(a.book.stop, 2998)
        step(p, bar(2, op=2997, close=2997), 0)
        self.assertEqual(a.sources, ["trend"])

    def test_rolling_gain_excludes_prior_profits_and_right_endpoint(self):
        fills = [{"exit_utc": stamp + ":00+00:00", "net_usd": value} for stamp, value in [
            ("2025-12-31T20:00", "10000"), ("2025-12-31T23:00", "900"),
            ("2026-01-01T00:00", "100"), ("2026-01-02T00:00", "-300"),
            ("2026-03-31T23:00", "5000")]]
        result = list(windows(fills, "2026-04-02T00:00:00+00:00", "2026-01-01"))
        self.assertEqual(result, [("2026-01-01", 3, 60, 1000, 700)])

    def test_rolling_windows_include_inactive_periods(self):
        result = list(windows([], "2026-05-02T00:00:00+00:00", "2026-01-01"))
        self.assertEqual([r[0] for r in result], ["2026-01-01", "2026-02-01"])
        self.assertTrue(all(r[2] is None and r[4] == 0 for r in result))
