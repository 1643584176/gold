import unittest

import numpy as np

from strategies.m1_entry_replay import sequence, suffix
from strategies.m1_entry_retest import Return, availability, follow, on_join, passage
from strategies.m1_market import Day, QuoteBlock, prefix


def session(prices):
    stamps = [f"2026-01-05T06:{j:02d}:00+00:00" for j in range(len(prices))]
    values = np.array(prices, dtype=np.int64)
    q = QuoteBlock(stamps, values.copy(), values.copy(), values.copy(), values.copy(),
                   np.full(len(prices), 20))
    return Day("2026-01-05", q, np.arange(len(prices))+360, len(prices)-1, stamps[-1])


class RetestTest(unittest.TestCase):
    def test_full_retest_mirrors_and_cannot_see_its_open(self):
        for side in (-1, 1):
            day = session([10000+side*x-(20 if side < 0 else 0)
                           for x in (80, -100, 10, 70, -50, 90, 100, 120, 20)])
            r = dict(edge=10000, opposite=10000-200*side, next_index=1,
                     side=side, signal=day.q.stamps[0])
            status, later = follow(day, r, day.cutoff)
            self.assertEqual(status, "signal")
            self.assertEqual(later["next_index"], 7)
            self.assertEqual(follow(prefix(day, 7), r, 7), (status, later))
            self.assertEqual(later["floor"], 10000-100*side)
            day.times[5:] += 2
            self.assertEqual(follow(day, r, day.cutoff), ("gap", None))

    def test_failed_and_invalid_are_distinct(self):
        r = Return(1000, 800)
        self.assertIsNone(r.update(970, 1010, "a"))
        self.assertFalse(r.start)
        self.assertIsNone(r.update(900, 920, "b"))
        self.assertIsNone(r.update(1050, 1070, "c"))
        self.assertEqual(r.update(900, 920, "d"), "failed")
        self.assertEqual(Return(1000, 800).update(760, 780, "x"), "invalid")

    def test_availability_requires_watching_from_first_return(self):
        day = session([1000]*10)
        q = day.q
        events = [dict(kind=k, start=q.stamps[i], next_index=j+1)
                  for k, i, j in [("first", 0, 0), ("late", 2, 4), ("first", 6, 6)]]
        counts = availability(day, events)
        self.assertEqual(counts, dict(starts=9, original=7, any=7, sooner=2))
        self.assertEqual(on_join(events, q.stamps[2])["kind"], "late")
        self.assertEqual(on_join(events, q.stamps[3])["next_index"], 7)
        self.assertIsNone(on_join(events, q.stamps[7]))

    def test_symmetric_passage_and_costs_use_open_and_closes(self):
        day = session([10000, 10050, 10080, 9900, 9700])
        day.q.op[1] = 10000
        day.q.high[1] = 20000
        row = dict(side=1, next_index=1)
        self.assertEqual(passage(day, row), ("same", day.q.stamps[2]))
        self.assertEqual(passage(day, row, costs=True), ("against", day.q.stamps[3]))
        day.times[2:] += 1
        self.assertEqual(passage(day, row)[0], "gap")

    def test_free_exits_and_reversals_never_backfill_late_signals(self):
        day = session([10000, 10000, 10200, 10400, 10300, 10000])
        rows = [dict(next_index=k, start=day.q.stamps[j]) for k, j in [(1, 0), (3, 1)]]
        self.assertEqual(suffix(day, rows).tolist(), [13600, 6800, 0, 0, 0])

    def test_no_original_fill_on_an_empty_day_and_no_same_open_flip(self):
        day = session([10000, 10000, 10020, 10030, 10040, 10010])
        self.assertEqual(sequence(day, [], "together"), ((), []))
        events = [dict(kind="first", next_index=k, side=side, invalid=10000-side*500,
                       start=day.q.stamps[k-1], signal=day.q.stamps[k-1]) for k, side in [(1, 1), (3, -1)]]
        trades, _ = sequence(day, events, "together")
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0][4], 3)
