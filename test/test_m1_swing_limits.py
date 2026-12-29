import unittest

from strategies.m1_market import parse_start
from strategies.m1_accounts import DAILY, FLOOR, INITIAL, MinimumDays, Trace, floor, local


class LossLimitsTest(unittest.TestCase):
    def test_drop_from_floating_peak_is_not_daily_loss(self):
        t = Trace(("2026-03-23T00:00:00+00:00",))
        self.assertTrue(t.mark("2026-03-27T17:23:00+00:00", 10728980, 10233360, 10233360))
        self.assertTrue(t.mark("2026-04-02T17:43:00+00:00", 10233360, 10147860))
        self.assertEqual(t.drop, 581120)
        self.assertEqual(t.day_loss, 85500)
        self.assertEqual(t.worst[-1], 9733360)

    def test_daily_open_is_unchanged_by_intraday_gains(self):
        t = Trace(("2026-01-01",))
        t.mark("2026-01-01T01:00:00+00:00", 10300000, INITIAL, 10300000)
        self.assertTrue(t.mark("2026-01-01T02:00:00+00:00", 10300000, INITIAL-DAILY))
        self.assertFalse(t.mark("2026-01-01T02:01:00+00:00", INITIAL, INITIAL-DAILY-1))

    def test_total_floor_can_be_stricter(self):
        self.assertEqual(floor(9200000), FLOOR)
        self.assertEqual(floor(10500000), INITIAL)
        t = Trace(("2026-01-01",))
        t.balance = 9200000
        self.assertTrue(t.mark("2026-01-02T01:00:00+00:00", 9200000, FLOOR))
        self.assertFalse(t.mark("2026-01-02T01:01:00+00:00", 9200000, FLOOR-1))

    def test_prague_midnight_and_unrealized_profit(self):
        self.assertEqual(local("2025-10-23T22:07:00+00:00"), "2025-10-24")
        self.assertEqual(local("2026-02-03T22:07:00+00:00"), "2026-02-03")
        t = Trace(("2025-10-23",))
        t.mark("2025-10-23T20:08:00+00:00", 10100000, 10010000)
        t.mark("2025-10-23T22:07:00+00:00", 10100000, 10099200, 10099200)
        t.mark("2025-10-24T06:00:00+00:00", 10099200, 9980000)
        self.assertEqual(t.day_loss, 20000)

    def test_early_target_does_not_roll_the_account(self):
        begin = parse_start("2026-01-28")
        book = MinimumDays(begin)
        book.opened.update(("2026-01-28", "2026-01-29", "2026-01-29"))
        book.risk.balance = 11000460
        book.finish(parse_start("2026-01-29"), "target_reached")
        self.assertEqual((book.start, book.risk.balance, len(book.accounts)), (begin, 11000460, 0))
        book.opened.update(("2026-01-30", "2026-02-02"))
        book.finish(parse_start("2026-02-02"), "target_reached")
        self.assertEqual(book.counts, [4])
        self.assertEqual(book.risk.balance, INITIAL)
        self.assertFalse(book.opened)

    def test_timeout_still_applies_when_days_are_missing(self):
        book = MinimumDays(parse_start("2026-01-01"))
        book.opened.add("2026-01-01")
        book.finish(parse_start("2026-01-14"), "failed_timeout")
        self.assertEqual(book.counts, [1])
        self.assertEqual(book.accounts[0][2], "failed_timeout")
