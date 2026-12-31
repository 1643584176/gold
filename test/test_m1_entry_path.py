import unittest

import numpy as np

from strategies.m1_entry_path import Observer, Retest, first_after
from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_trend_record import Trend, classify
from strategies.m1_trend_audit import recovery


def session(prices):
    values = np.array(prices)
    stamps = [str(i) for i in range(len(values))]
    q = QuoteBlock(stamps, values.copy(), values.copy(), values.copy(), values.copy(),
                   np.full(len(values), 20))
    return Day("test", q, np.arange(len(values))+360, len(values)-1, stamps[-1])


class EntryPathTest(unittest.TestCase):
    def test_down_break_quote_pair_and_both_exits_from_range(self):
        for final, side in ((879, -1), (1121, 1)):
            r = Retest(-1, 1000, "a", -900, "a")
            for b, stamp in [(1010, "b"), (1100, "c"), (999, "d"), (970, "e"), (880, "f")]:
                self.assertEqual(r.observe(b, b+20, stamp), 0)
            self.assertEqual((r.returned, r.retested, r.opposite), ("b", "e", -1120))
            self.assertEqual(r.observe(final, final+20, "g"), side)

    def test_high_break_needs_a_return_and_retest(self):
        r = Retest(1, 1000, "a", 1120, "a")
        for i, b in enumerate([1160, 1050, 920, 900, 970, 1010, 1180]):
            self.assertEqual(r.observe(b, b+20, str(i)), 0)
        self.assertEqual((r.edge, r.opposite), (1180, 900))
        self.assertEqual(r.observe(879, 899, "x"), -1)

    def test_use_broken_pivot_and_pre_entry_prefix(self):
        day = session([300000, 305000, 302000, 304000, 305100, 304700, 305300, 305800, 306000])
        result = Observer().scan(day)
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["level"], result[0]["next_index"]), (305000, 7))
        self.assertEqual(result, Observer().scan(prefix(day, 7)))
        day.times[6:] += 1
        self.assertEqual(Observer().scan(day), [])

    def test_joining_after_a_signal_does_not_backfill(self):
        rows = [dict(signal="2025-10-14T09:14:00+00:00"), dict(signal="2025-10-14T17:00:00+00:00")]
        self.assertEqual(first_after(rows, "2025-10-14T09:14Z"), rows[0])
        self.assertEqual(first_after(rows, "2025-10-14T09:14:01Z"), rows[1])
        self.assertIsNone(first_after(rows, "2025-10-14T17:01Z"))

    def test_trend_record_survives_renewal_but_not_gap(self):
        t = Trend()
        first = session([300000, 305000, 302000, 304000, 305100, 306000, 307000])
        state = t.scan(first)[-1]
        self.assertEqual(state[1:], ((300000, "0"), "4", (306000, "5")))
        second = session([303000, 305000, 307000, 308000, 309000])
        second.times[3:] += 2
        later = t.scan(second)
        self.assertEqual(later[2][1:], ((300000, "0"), "4", (307000, "2")))
        self.assertIsNone(later[3])

    def test_stop_minute_cannot_supply_an_extreme(self):
        day = session([100, 100, 101, 130, 125, 120, 100])
        slow = [((1,), None, None, (101, "0"))]*6
        fast = [(-1,)]*6
        value = classify(day, slow, fast, (1, 1, 100, 80, 3), 5)
        self.assertEqual((value["best"], value["group"]), (101, "stalled"))

    def test_recovery_must_pass_the_original_favourable_extreme(self):
        day = session([100, 120, 110, 117, 114, 109, 125])
        tr = (1, 1, None, None, 6, None, None, [50, 20, 40, 35, 10])
        row = recovery(day, tr, 2, 6, 116, 110)
        self.assertEqual((row["recovered"], row["lost"], row["outcome"]), ("3", "4", "failed"))
