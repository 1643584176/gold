import unittest
from datetime import date, datetime, timedelta, timezone

from strategies.m1_ftmo_weekly import Study, simulate


DAY = "2026-01-05"
START = datetime(2026, 1, 5, 8, tzinfo=timezone.utc)


def frame(i, op=3000, close=None, bottom=2990, low=None, tight=2995):
    stamp = (START + timedelta(minutes=i)).isoformat()
    close = op if close is None else close
    common = (stamp, op, max(op, close) + 1, min(op, close) if low is None else low,
              close, 0.2, 0.2, None, False, None)
    return common, DAY, 540 + i, True, 1005, {}, {}, (3600, bottom), (3600, tight), 0


def opened(ounces=20, *, stress=False, label="all_signals", stop=2990):
    study = Study(label, stress, ounces, DAY)
    study.advance(frame(0, bottom=stop), 1, "impulse")
    study.advance(frame(1, bottom=stop), 0, None)
    return study


class WeeklyTest(unittest.TestCase):
    def test_size_changes_entry_risk_and_unrealized_loss(self):
        large = opened(stop=2700).chain.accounts[0]
        small = opened(10, stop=2700).chain.accounts[0]
        self.assertEqual((large.skipped, large.book.side), (1, 0))
        self.assertEqual((small.skipped, small.book.side), (0, 1))
        s = opened()
        s.advance(frame(2, low=2991), 0, None)
        self.assertEqual(s.chain.accounts[0].max_daily, 185)
        self.assertEqual(s.chain.accounts[0].balance, 100000)

    def test_gap_through_stop_can_fail_before_close(self):
        s = opened()
        s.advance(frame(2, op=2749), 0, None)
        a = s.chain.accounts[0]
        self.assertEqual(a.status, "failed_daily")
        self.assertEqual(a.max_daily, 5025)
        self.assertFalse(a.settlements)

    def test_commission_scales_per_fill(self):
        for ounces in (10, 20):
            s = opened(ounces, stress=True)
            s.advance(frame(2, low=2989), 0, None)
            a = s.chain.accounts[0]
            self.assertAlmostEqual(a.balance, 100000 - ounces * 10.4 - 2 * ounces / 10)

    def test_target_requires_next_open_and_only_chain_restarts(self):
        s = opened()
        s.advance(frame(2, close=3501), 0, None)
        a = s.chain.accounts[0]
        self.assertTrue(a.target_pending)
        self.assertEqual(a.status, "pending")
        s.advance(frame(3, op=3501), 0, None)
        self.assertEqual((a.status, a.balance), ("target_reached", 110014))
        s.advance(frame(4), 0, None)
        self.assertEqual([b.balance for b in s.chain.accounts], [110014, 100000])
        s.roll(date(2026, 1, 19))
        self.assertEqual([r[1] for r in s.results if r[2] == "target_reached"], [7, 14])
        self.assertEqual(len(s.results), 9)
        self.assertEqual(s.results[1][5], 0)
        small = opened(10)
        small.advance(frame(2, close=3501), 0, None)
        self.assertFalse(small.chain.accounts[0].target_pending)

    def test_protection_from_close_is_not_retroactive(self):
        s = opened(label="protect")
        s.advance(frame(2, close=3011, tight=2998, low=2996), 0, None)
        a = s.chain.accounts[0]
        self.assertEqual((a.book.stop, a.book.side), (2998, 1))
        s.advance(frame(3, op=3010, low=2997), 0, None)
        self.assertAlmostEqual(a.balance, 99954)

    def test_duplicate_quote_aborts_replay(self):
        bar = (START.isoformat(), 3000, 3001, 2999, 3000, 1, 20, 0)
        self.assertIsNone(simulate([bar, bar], 10, False, DAY))
