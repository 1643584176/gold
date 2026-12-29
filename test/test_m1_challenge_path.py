import json
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix, parse_start
from strategies.m1_accounts import INITIAL, TARGET, PathBook, limited, defensive
from strategies.m1_execution import order, diagnostic, rebuild, costlier, net
from strategies.m1_setup import displacement, buy_dip, active


def session():
    start = datetime(2026, 1, 5, 5, tzinfo=timezone.utc)
    stamps = [(start+timedelta(minutes=i)).isoformat() for i in range(90)]
    price = np.full(90, 200000)
    price[3:] -= 500
    q = QuoteBlock(stamps, price.copy(), price+10, price-10, price.copy(), np.full(90, 20))
    return Day("2026-01-05", q, np.arange(300, 390), 89, stamps[-1])


class ChallengePathTest(unittest.TestCase):
    def test_closed_bar_then_next_quote_and_early_exit(self):
        day = session()
        main = order(day, 61, -1)
        base = (main, None)
        self.assertEqual(displacement(prefix(day, 4), 1), (4, -1))
        self.assertIsNone(displacement(prefix(day, 3), 1))
        trade, retained, _ = buy_dip(day, base)
        self.assertEqual((trade[0], trade[1], trade[4]), (4, 1, 45))
        self.assertIs(retained, main)
        self.assertIs(buy_dip(day, base, 6), base)
        self.assertEqual(buy_dip(day, base, delay=2)[0][0], 6)

    def test_upward_first_or_an_earlier_entry_cancels_dip(self):
        day = session()
        base = (order(day, 61, -1), None)
        early = (order(day, 4, -1), *base)
        self.assertIs(buy_dip(day, early), early)
        day.q.close[1] += 501
        self.assertIs(buy_dip(day, base), base)

    def test_replacement_and_reduced_frequency(self):
        day = session()
        main = order(day, 61, -1)
        old = (order(day, 10, -1), main, None)
        new = buy_dip(day, old)
        self.assertEqual(len(new), 3)
        self.assertEqual(new[0][0], 4)
        self.assertIs(limited(day, new)[0], main)
        rows = json.loads(json.dumps(diagnostic(day, new), default=int))
        self.assertEqual(diagnostic(day, rebuild(day, rows)), diagnostic(day, new))
        rows[0][3] += 1
        self.assertIsNone(rebuild(day, rows))

    def test_no_wait_through_missing_quote(self):
        day = session()
        day.times[5:] += 1
        base = (order(day, 61, -1), None)
        self.assertIs(buy_dip(day, base, delay=1), base)

    def test_early_target_does_not_finalize_peak(self):
        b = PathBook(parse_start("2026-01-05"))
        b.opened.update(["2026-01-05", "2026-01-06"])
        b.risk.possible_peak = b.risk.balance = TARGET
        b.finish(parse_start("2026-01-06"), "target_reached")
        self.assertEqual(b.peaks, [])
        b.opened.update(["2026-01-07", "2026-01-08"])
        b.finish(parse_start("2026-01-08"), "target_reached")
        self.assertEqual(b.peaks, [1000000])

    def test_guard_uses_settled_loss_and_resets_at_deadline(self):
        day = session()
        b = PathBook(parse_start(day.date))
        b.risk.minimum = INITIAL-400_000
        self.assertFalse(defensive(b, parse_start("2026-01-06")))
        b.risk.balance = INITIAL-200_000
        self.assertTrue(defensive(b, parse_start("2026-01-06")))
        self.assertFalse(defensive(b, parse_start("2026-01-19")))
        b.finishing = True
        self.assertFalse(defensive(b, parse_start("2026-01-06")))

    def test_range_needs_twenty_completed_sessions(self):
        self.assertFalse(active([6000]*19))
        self.assertFalse(active([5000]*19+[4999]))
        self.assertTrue(active([5000]*20))

    def test_extra_cost_reduces_marks_and_settled_result(self):
        for side in (1, -1):
            trade = order(session(), 61, side)
            worse = costlier(trade, 20)
            self.assertEqual(net(worse), net(trade)-400)
            np.testing.assert_array_equal(worse[7], trade[7]-400)
