import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_pivot_capacity import endpoints, peak
from strategies.m1_pivot_race import conflicts, exit_signal, follow, race, verify_retries


def session(prices):
    values = np.array(prices)
    stamps = [str(i) for i in range(len(values))]
    q = QuoteBlock(stamps, values.copy(), values.copy(), values.copy(), values.copy(),
                   np.full(len(values), 20))
    return Day("test", q, np.arange(len(values))+360, len(values)-1, stamps[-1])


class RaceTest(unittest.TestCase):
    def test_inherited_and_fresh_conflict_are_separate(self):
        day = session([100]*8)
        up, down = (1, 90, 95, 0), (-1, 110, 105, 0)
        big = [up]*7
        small = [down, down, None, (-1, 115, 107, 3), None, (-1, 110, 106, 5), None]
        self.assertEqual(conflicts(day, big, small, 1, 1, 7), {"entry": 0, "fresh": 3})
        big[3] = None
        self.assertEqual(conflicts(day, big, small, 1, 1, 7), {"entry": 0})
        self.assertEqual(conflicts(day, big, small, 3, 1, 3), {})

    def test_wick_can_extend_but_close_recovers_mirrored(self):
        for side in (1, -1):
            day = session([1000+side*v for v in (5, -2, -1, 1, -8, 5)])
            extreme = day.q.low if side > 0 else day.q.high
            extreme[1:3] = [1000-side*4, 1000-side*6]
            r = follow(day, side, 0, 5, 1000, 1000+side*10)
            self.assertEqual(r["second"], "recover")
            self.assertEqual(r["h"], 3)
            self.assertEqual(exit_signal(r, "breach"), 1)
            self.assertIsNone(exit_signal(r, "extend"))
            touch = race(day, side, 1, 5, side*r["extreme"], side*1000, second=True, touches=True)
            self.assertEqual(touch, ("extend", 2))

    def test_freeze_extreme_before_later_close_and_exclude_stop_minute(self):
        day = session([105, 101, 99, 98, 96, 105])
        day.q.low[2] = 98
        r = follow(day, 1, 0, 5, 100, 110)
        self.assertEqual((r["first"], r["second"], r["extreme"]), ("breach", "extend", 98))
        self.assertEqual(exit_signal(r, "extend"), 4)
        self.assertEqual(follow(prefix(day, 5), 1, 0, 5, 100, 110), r)
        self.assertEqual(follow(day, 1, 0, 4, 100, 110)["second"], "exit")
        self.assertEqual(follow(day, 1, 0, 2, 100, 110)["first"], "exit")

    def test_no_inferred_order_within_one_bar_or_gap(self):
        day = session([105, 110, 98, 97, 97])
        day.q.low[1] = 90
        self.assertEqual(race(day, 1, 0, 4, 100, 110, touches=True), ("ambiguous", 1))
        self.assertEqual(follow(day, 1, 0, 4, 100, 110)["first"], "cancel")
        day.times[1:] += 1
        self.assertEqual(follow(day, 1, 0, 4, 100, 110)["first"], "gap")
        self.assertEqual(race(day, 1, 0, 1, 100, 110), ("gap", 1))

    def test_paper_stop_is_required_for_a_retry(self):
        day = session([100]*24)
        second = (2, 1, 110, 80, 3)
        third = (20, 1, 110, 80, 23)
        base = (None, second, third)
        day.q.op[0] = 130
        day.q.close[19] = day.q.high[19] = 110
        self.assertFalse(verify_retries(day, base, 0, 1, None))
        day.q.low[3] = 79
        self.assertTrue(verify_retries(day, base, 0, 1, None))
        day.q.low[2] = 79
        self.assertFalse(verify_retries(day, base, 0, 1, None))


class CapacityTest(unittest.TestCase):
    def test_signal_at_close_excludes_earlier_peaks_and_same_bar(self):
        for side in (1, -1):
            day = session([1000+side*x for x in (0, 0, -100, 300, 150, 10)])
            trade = dict(entry="1", exit="5", side=side, pnl=-1000)
            event = dict(signal="3", first="breach", first_at="4")
            r = endpoints(day, trade, event)
            self.assertEqual([r[k] for k in ("failed", "conflict", "regular")], [-1000, 1800, 4800])
            self.assertEqual([r[k] for k in ("entry", "exit", "either", "both")],
                             [1000, 4800, 4800, 6800])
            self.assertEqual((r["earlier"], r["uncovered"]), (4800, 1800))
            absent = endpoints(day, trade, None)
            self.assertEqual((absent["earlier"], absent["uncovered"]), (-1000, 4800))

    def test_preserve_same_minute_loss_and_require_four_dates(self):
        trade = dict(entry="1", exit="1", side=1, pnl=-3000)
        r = endpoints(session([100, 100, 100]), trade, None)
        self.assertEqual((r["all"], r["both"]), (-3000, 0))
        rows = [dict(day=d, net=v) for d, v in zip("AABCDD", [50, 70, -10, 5, -30, -5])]
        self.assertEqual(peak(rows, "net"), 85)
