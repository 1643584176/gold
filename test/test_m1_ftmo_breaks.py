import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_ftmo_breaks import BreakCalendar, CALENDAR
from strategies.m1_ftmo_break_audit import check, gaps
from strategies.m1_ftmo_sequence import Sequence
from strategies.m1_ftmo_weekly import Study


START = datetime(2026, 1, 5, 10, tzinfo=timezone.utc)
M = timedelta(minutes=1)


def bar(i, side=0, price=3000):
    return ((START + i * M).isoformat(), price, price, price, price, 0.2, 0.2,
            None, False, None, side, (3010, 2990), 25)


def calendar(minutes=121, known=-10):
    return BreakCalendar([(START + known * M, START + 20 * M, START + (20 + minutes) * M)])


class BreakTest(unittest.TestCase):
    def test_strict_two_hours_and_announcement_time(self):
        self.assertEqual(calendar(120).phase(bar(5)[0]), "open")
        self.assertEqual(calendar().phase(bar(4)[0]), "open")
        self.assertEqual(calendar().phase(bar(5)[0]), "flatten")
        self.assertEqual(calendar(known=10).phase(bar(9)[0]), "open")
        self.assertEqual(calendar(known=10).phase(bar(10)[0]), "flatten")
        self.assertEqual(calendar().phase(bar(20)[0]), "closed")
        self.assertEqual(calendar().phase(bar(141)[0]), "open")

    def test_preclose_long_and_short_at_actual_open(self):
        for side in (1, -1):
            p = Sequence("breakout")
            p.calendar = calendar()
            p.step(bar(0, side))
            p.step(bar(1))
            p.step(bar(7, -side, 3000 + side))
            a = p.accounts[-1]
            self.assertEqual(a.balance, 100007)
            self.assertEqual(a.book.trades[0].exit_utc, bar(7)[0])
            self.assertIn(bar(7)[0], p.break_exits)
            self.assertFalse(a.book.side or a.book.pending)

    def test_cancel_pending_and_block_until_reopen(self):
        p = Sequence("breakout")
        p.calendar = calendar()
        p.step(bar(4, 1))
        for i in (5, 12, 20, 140):
            p.step(bar(i, 1))
            b = p.accounts[-1].book
            self.assertFalse(b.pending or b.side)
        p.step(bar(141, -1))
        p.step(bar(142))
        self.assertEqual(b.side, -1)

    def test_missed_close_cannot_win_on_reopening_gap(self):
        p = Sequence("breakout")
        p.calendar = calendar()
        p.step(bar(0, 1))
        p.step(bar(1))
        p.step(bar(141, price=4100))
        p.step(bar(142, 1))
        a = p.accounts[-1]
        self.assertEqual(len(p.accounts), 1)
        self.assertEqual(a.status, "failed_market_break")
        self.assertEqual(a.book.trades[0].exit_utc, bar(141)[0])

    def test_no_fill_on_a_quote_during_announced_closure(self):
        p = Sequence("breakout")
        p.calendar = calendar()
        p.step(bar(0, 1))
        p.step(bar(1))
        p.step(bar(30, price=4100))
        a = p.accounts[-1]
        self.assertEqual(a.status, "failed_market_break")
        self.assertFalse(a.book.trades)

    def test_unannounced_gap_does_not_backfill_or_confirm_a_pass(self):
        for i, status in ((122, "pending"), (123, "failed_unverified_gap")):
            p = Sequence("breakout")
            p.step(bar(0, 1))
            p.step(bar(1))
            p.step(bar(i))
            a = p.accounts[0]
            self.assertEqual(a.status, status)
            self.assertEqual(bool(a.book.side), i == 122)
            if i == 123:
                self.assertEqual(a.book.trades[0].exit_utc, bar(i)[0])

    def test_weekend_and_summer_and_winter_early_closes(self):
        for stamp in ("2026-10-23T21:59", "2026-06-19T16:45", "2026-11-26T19:15",
                      "2026-12-24T18:30"):
            self.assertEqual(CALENDAR.phase(stamp + ":00+00:00"), "flatten")
        self.assertEqual(CALENDAR.phase("2026-06-19T17:00:00+00:00"), "closed")
        self.assertEqual(CALENDAR.phase("2026-10-24T01:30:00+00:00"), "closed")
        self.assertEqual(CALENDAR.phase("2026-10-26T10:00:00+00:00"), "open")
        self.assertEqual(CALENDAR.phase("2020-11-27T16:15:00+00:00"), "flatten")
        self.assertEqual(CALENDAR.phase("2026-11-27T16:15:00+00:00"), "open")

    def test_archived_check_uses_missing_minutes_and_holding_intervals(self):
        self.assertEqual(list(gaps([bar(0)[0], bar(121)[0]])), [])
        periods = list(gaps([bar(0)[0], bar(122)[0]]))
        self.assertEqual(periods, [(START, START + 122 * M)])
        ends = [START + 122 * M]
        self.assertEqual(check(START, ends[0], [START], ends), (True, False, False))
        self.assertFalse(any(check(ends[0], ends[0] + M, [START], ends)))
        early = datetime(2026, 6, 19, 17, tzinfo=timezone.utc)
        self.assertEqual(check(early - 30 * M, early, [], []), (False, True, False))
        self.assertEqual(check(early - 5 * M, early - M, [], []), (False, False, True))

    def test_rolling_and_continuous_accounts_use_the_same_rule(self):
        study = Study("with_rejection", False, 20, "2026-01-05")
        paths = (study.chain, *study.origins.values())
        for path in paths:
            path.calendar = calendar()
        for i in (0, 1, 5):
            b = bar(i)
            frame = (b[:10], "2026-01-05", 660 + i, True, 1005, {}, {}, b[11], None, 0)
            study.advance(frame, int(i == 0), "trend")
        for path in paths:
            self.assertEqual(path.accounts[0].book.trades[0].exit_utc, bar(5)[0])
