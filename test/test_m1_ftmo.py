import unittest

from strategies.m1_ftmo import Challenge, local_day
from strategies.m1_ftmo_target import compare


SIGNAL = "2026-01-05T22:57:00+00:00"
ENTRY = "2026-01-05T22:58:00+00:00"
LATER = "2026-01-05T22:59:00+00:00"
RESET = "2026-01-05T23:00:00+00:00"


class FtmoTest(unittest.TestCase):
    def setUp(self):
        self.a = Challenge("hybrid", "2026-01-01")

    def enter(self, side=1, stop=2900):
        self.a.signal(SIGNAL, 3000, 0.2, (side, stop), side == 1, stop if side < 0 else None)
        self.a.quote(ENTRY, 3000, 3001, 2999, 3000, 0.2)
        self.assertEqual(self.a.book.side, side)

    def test_prague_daylight_saving(self):
        self.assertEqual(local_day(LATER), "2026-01-05")
        self.assertEqual(local_day(RESET), "2026-01-06")
        self.assertEqual(local_day("2026-07-05T22:00:00+00:00"), "2026-07-06")

    def test_float_below_limit_even_if_close_recovers(self):
        self.a.reset("2026-01-05")
        self.a.balance = 103000
        self.enter(stop=2300)
        self.a.quote(RESET, 3000, 3001, 2500, 3001, 0.2)
        self.assertEqual(self.a.midnight, 103000)
        self.assertEqual(self.a.status, "failed_daily")
        self.assertEqual(self.a.max_daily, 5002.50)
        self.assertEqual(len(self.a.book.trades), 0)

    def test_short_mark_includes_ask_spread(self):
        self.a.reset("2026-01-05")
        self.a.balance = 103000
        self.enter(-1, 3700)
        self.a.quote(RESET, 3000, 3499.90, 2999, 3000, 0.2)
        self.assertEqual(self.a.status, "failed_daily")
        self.assertEqual(self.a.max_daily, 5001.5)

    def test_midnight_breach_before_next_quote(self):
        self.a.reset("2026-01-05")
        self.a.balance = 103000
        self.enter(stop=2300)
        self.a.quote(LATER, 3000, 3001, 2450, 2450, 0.2)
        self.assertEqual(self.a.status, "pending")
        self.a.quote("2026-01-06T01:00:00+00:00", 3000, 3001, 2999, 3000, 0.2)
        self.assertEqual((self.a.status, self.a.end), ("failed_daily", RESET))
        self.assertEqual(len(self.a.open_days), 1)

    def test_non_trailing_limits_and_equality(self):
        self.a.reset("2026-01-05")
        self.assertTrue(self.a.observe(ENTRY, 108000))
        self.assertTrue(self.a.observe(LATER, 95000))
        self.a.balance = 93500
        self.a.reset("2026-01-06")
        self.assertTrue(self.a.observe(RESET, 90000))
        self.assertFalse(self.a.observe(RESET, 89999.99))
        self.assertEqual(self.a.status, "failed_total")

    def test_preflight_includes_commission(self):
        self.a.commission = 1
        self.a.signal(SIGNAL, 3000, 0.2, (1, 2500.4), True, None)
        self.a.quote(ENTRY, 3000, 3001, 2999, 3000, 0.2)
        self.assertEqual((self.a.skipped, self.a.book.side, self.a.balance), (1, 0, 100000))
        self.assertFalse(self.a.open_days)

    def test_stop_precedes_deeper_bar_low(self):
        self.a.commission = 2
        self.enter()
        self.a.quote(LATER, 3000, 3001, 2300, 3000, 0.2)
        self.assertEqual(self.a.status, "pending")
        self.assertEqual(self.a.minimum, 98993)
        self.assertEqual(self.a.balance, 98993)

    def test_gap_through_stop_and_both_limits(self):
        self.enter()
        self.a.quote(LATER, 1900, 3001, 1800, 3000, 0.2)
        self.assertEqual(self.a.status, "failed_both")
        self.a.quote(RESET, 3000, 3001, 2999, 3000, 0.2)
        self.assertEqual(self.a.end, LATER)

    def test_target_on_first_entry_day_only_after_closing(self):
        self.enter()
        self.a.quote(LATER, 3000, 4030, 2999, 4020, 0.2)
        self.assertGreater(self.a.equity, 110000)
        self.assertEqual(self.a.status, "pending")
        self.a.signal(LATER, 4020, 0.2, (1, 4000.30), False, None)
        self.a.quote(RESET, 4020, 4021, 4000, 4000, 0.2)
        self.assertEqual(self.a.open_days, {"2026-01-05"})
        self.assertEqual(self.a.balance, 110000)
        self.assertEqual((self.a.status, self.a.end), ("target_reached", RESET))
        self.a.signal(RESET, 4000, 0.2, (1, 3900), True, None)
        self.assertIsNone(self.a.book.pending)

    def test_target_exit_waits_for_close_then_fills_at_next_open(self):
        self.a = Challenge("hybrid", "2026-01-01", exit_at_target=True)
        self.a.balance = 109900
        self.enter()
        self.a.quote(LATER, 3000, 3020, 2999, 3010.30, 0.2)
        self.assertTrue(self.a.target_pending)
        self.assertEqual(self.a.status, "pending")
        self.assertFalse(self.a.book.trades)
        self.a.quote(RESET, 3011, 3020, 2400, 3000, 0.2)
        self.assertEqual(self.a.balance, 110007)
        self.assertEqual(self.a.status, "target_reached")
        self.assertEqual(self.a.target_exits, [RESET])
        self.assertEqual(self.a.book.side, 0)

    def test_intrabar_high_and_fees_do_not_trigger_exit(self):
        self.a = Challenge("hybrid", "2026-01-01", 2, exit_at_target=True)
        self.a.balance = 109900
        self.enter()
        self.a.quote(LATER, 3000, 3030, 2999, 3010.60, 0.2)
        self.assertGreater(self.a.equity, 110000)
        self.assertFalse(self.a.target_pending)
        self.a.quote(RESET, 3011, 3012, 2990, 2990, 0.2)
        self.assertEqual(self.a.book.side, 1)

    def test_short_uses_close_spread_then_actual_ask_after_gap(self):
        self.a = Challenge("volume_half", "2026-01-01", exit_at_target=True)
        self.a.balance = 109900
        self.enter(-1, 3100)
        self.a.quote(LATER, 3000, 3001, 2980, 2989.5, 0.2, close_spread=0.8)
        self.assertFalse(self.a.target_pending)
        self.a.quote(RESET, 2990, 2991, 2980, 2989, 0.8, close_spread=0.6)
        self.assertTrue(self.a.target_pending)
        stamp = "2026-01-06T01:00:00+00:00"
        self.a.quote(stamp, 2995, 2996, 2994, 2995, 0.6)
        self.assertEqual(self.a.target_exits, [stamp])
        self.assertEqual(self.a.balance, 109943)
        self.assertEqual(self.a.status, "pending")
        self.assertFalse(self.a.target_pending)
        self.assertEqual(self.a.book.side, 0)

    def test_target_exit_does_not_override_gap_failure(self):
        self.a = Challenge("hybrid", "2026-01-01", exit_at_target=True)
        self.a.balance = 109900
        self.enter()
        self.a.quote(LATER, 3000, 3020, 2999, 3015, 0.2)
        self.a.quote(RESET, 2400, 3000, 2300, 3000, 0.2)
        self.assertEqual(self.a.status, "failed_daily")
        self.assertFalse(self.a.target_exits)

    def test_equal_observation_windows_and_paired_savings(self):
        accounts = []
        for early in (False, True):
            for start in ("2026-01-01", "2026-03-01", "2026-04-01"):
                a = Challenge("hybrid", start, exit_at_target=early)
                accounts.append(a)
                a.end = "2026-04-15T00:00:00+00:00"
                if start != "2026-04-01":
                    a.status = "target_reached"
                    a.end = "2026-03-02T00:00:00+00:00" if early else "2026-03-03T00:00:00+00:00"
        results = list(compare(accounts))
        self.assertEqual(results[0], ("hybrid", 90, 1, 1, 1, 1, 1, 0, 1440))
        self.assertEqual(results[1][2], 0)
        self.assertEqual(results[3][2:6], (3, 2, 2, 2))
