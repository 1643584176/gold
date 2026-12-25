import unittest
from datetime import datetime

from strategies.m1_ftmo import PRAGUE
from strategies.m1_ftmo_intraday import DailySignals, Intraday, beijing_cutoff, covers_cost


def tick(path, when, direction=0, price=3000.0, ready=True, low=None):
    stamp = when + ":00+00:00"
    local = datetime.fromisoformat(stamp).astimezone(PRAGUE)
    bar = (stamp, price, price, price if low is None else low, price, 0.2, 0.2,
           None, False, None, direction, (3010, 2990), 25)
    path.process(bar, local.date().isoformat(), local.hour * 60 + local.minute, ready)
    return path.accounts[-1]


class IntradayTest(unittest.TestCase):
    def test_winter_exit_uses_open_and_no_reentry(self):
        p = Intraday("channel")
        tick(p, "2026-01-05T16:58", 1)
        a = tick(p, "2026-01-05T16:59", -1)
        self.assertEqual(a.book.side, 1)
        tick(p, "2026-01-05T17:00", 1, 3001, low=2100)
        self.assertEqual(a.balance, 100007)
        self.assertEqual(a.book.side, 0)
        self.assertEqual(a.target_exits, [])
        self.assertIn(a.book.trades[0].exit_utc, p.deadlines)
        tick(p, "2026-01-05T17:01", 1)
        self.assertIsNone(a.book.pending)

    def test_summer_short_charged_ask_at_next_available_quote(self):
        p = Intraday("expansion")
        tick(p, "2026-07-01T15:58", -1)
        a = tick(p, "2026-07-01T15:59")
        tick(p, "2026-07-01T16:07", price=2999)
        self.assertEqual(a.balance, 100007)
        self.assertTrue(a.book.trades[0].exit_utc.startswith("2026-07-01T16:07"))
        self.assertEqual(a.gaps, 1)

    def test_cutoff_and_warmup_block_new_orders(self):
        p = Intraday("channel")
        a = tick(p, "2026-01-05T16:58", 1, ready=False)
        self.assertIsNone(a.book.pending)
        tick(p, "2026-01-05T16:59", 1)
        self.assertIsNone(a.book.pending)
        tick(p, "2026-01-06T09:00", 1)
        tick(p, "2026-01-06T09:01", ready=False)
        self.assertEqual(a.book.side, 1)

    def test_missing_rest_of_day_does_not_backfill(self):
        p = Intraday("filtered")
        tick(p, "2026-01-05T10:00", 1)
        a = tick(p, "2026-01-05T10:01")
        tick(p, "2026-01-06T01:01", 1, 2998)
        self.assertEqual(a.book.trades[0].exit_utc, "2026-01-06T01:01:00+00:00")
        self.assertEqual(a.balance, 99977)
        self.assertIsNone(a.book.pending)

    def test_gap_through_daily_limit_precedes_forced_exit(self):
        p = Intraday("channel")
        tick(p, "2026-01-05T16:58", 1)
        a = tick(p, "2026-01-05T16:59")
        tick(p, "2026-01-05T17:00", price=2400)
        self.assertEqual(a.status, "failed_daily")
        self.assertFalse(a.book.trades)

    def test_new_day_discards_stale_entry(self):
        p = Intraday("channel")
        a = tick(p, "2026-01-05T10:00", -1)
        tick(p, "2026-01-06T09:30")
        self.assertFalse(a.book.pending or a.book.side or a.open_days)

    def test_indicators_use_prior_channel_and_pre_signal_volatility(self):
        s = DailySignals()
        for _ in range(1440):
            s.update("a", 100, 101, 99, 100)
        self.assertEqual(s.update("a", 100, 200, 99, 102)[:3], (1, 0, 0))
        self.assertEqual(s.update("b", 100, 210, 99, 209)[:3], (0, 0, 0))
        self.assertEqual(s.count, 1)
        for _ in range(179):
            s.update("b", 100, 103, 97, 100)
        self.assertEqual(s.update("b", 100, 101, 95, 100.5)[:3], (0, 0, 1))

    def test_filter_accounts_for_spread(self):
        self.assertTrue(covers_cost(0.0005, 3000, 0.20))
        self.assertFalse(covers_cost(0.0005, 3000, 0.40))

    def test_beijing_deadline_in_both_seasons(self):
        for date, hour in (("2026-01-05", 16), ("2026-07-01", 17)):
            p = Intraday("expansion")
            for m in (43, 44, 45):
                stamp = f"{date}T15:{m}:00+00:00"
                local = datetime.fromisoformat(stamp).astimezone(PRAGUE)
                self.assertEqual(beijing_cutoff(local), hour * 60 + 45)
                bar = (stamp, 3000, 3001, 2999, 3000, 0.2, 0.2, None, False, None,
                       1, (3010, 2990), 25)
                p.process(bar, date, local.hour * 60 + m, True, beijing_cutoff(local))
            a = p.accounts[0]
            self.assertEqual(a.book.side, 0)
            self.assertEqual(a.book.trades[0].exit_utc, f"{date}T15:45:00+00:00")
            self.assertIsNone(a.book.pending)
