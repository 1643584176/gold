import unittest
import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_passage_replay import execute, retreat, schedules, verify
from strategies.m1_passage_review import inspect
from strategies.m1_vbt_passage import (apply_grid, count_at, previous_passages,
                                       scale, triggers)


def session(values, at=355):
    close = np.array(values, dtype=np.int64)+200000
    opening = np.r_[close[0], close[:-1]]
    quotes = QuoteBlock([str(i) for i in range(len(values))], opening,
                        np.maximum(opening, close), np.minimum(opening, close),
                        close, np.full(len(close), 20))
    return Day("sample", quotes, at+np.arange(len(values)), len(values)-1, quotes.stamps[-1])


class PassageTest(unittest.TestCase):
    def test_price_only_confirmation_and_return(self):
        for s in (1, -1):
            day = session([s*p for p in (0, 10, 0, 10, 11, 10, 9, -1, -3, -4)])
            events = list(triggers(day, 10))
            self.assertEqual(events, [(5, 0, s, 1, 2, 4), (7, 1, s, 1, 2, 4),
                                      (8, 0, -s, 2, 3, 7)])
            for event in events:
                self.assertEqual(list(triggers(prefix(day, event[0]), 10))[-1], event)
            self.assertEqual(list(triggers(prefix(day, 4), 10)), [])

    def test_gap_resets_and_no_fill_at_cutoff(self):
        day = session([0, 10, 0, 11, 7, 6])
        self.assertEqual(len(list(triggers(day, 10))), 1)
        day.times[4:] += 2
        self.assertEqual(list(triggers(day, 10)), [])
        day = session([0, 10, 0, 11, 7, 6])
        day.times[2:] += 2
        self.assertEqual(list(triggers(day, 10)), [])

    def test_equality_and_nonconsecutive_closes_never_count(self):
        day = session([0, 10, 2, 5, 10, 2, 2, 8])
        day.times[5:] += 2
        intervals = previous_passages(day)
        self.assertEqual(count_at(intervals, 200005), 2)
        self.assertEqual(count_at(intervals, 200010), 0)
        self.assertEqual(count_at(intervals, 200009), 3)

    def test_policies_change_only_at_a_second_passage(self):
        p = np.array([0, 1, 2, 3])
        match = np.array([8, 8, 8, 4])
        phase, side = np.zeros(4), np.ones(4)
        for i, wanted in enumerate(([1, 1, 1, 0], [-1, -1, -1, 0],
                                    [1, 1, -1, 0], [-1, -1, 1, 0])):
            np.testing.assert_array_equal(apply_grid(match, phase, side, p, 8, 0, i, 0), wanted)
            np.testing.assert_array_equal(apply_grid(match, phase, side, p, 8, 1, i, 1), np.zeros(4))
        self.assertEqual(scale([800]*19+[801], 8), 101)

    def test_wrong_indicator_code_is_rejected(self):
        previous = session([5, 20, 3, 0])
        day = session([0, 10, 0, 11, 7, 6])
        row = [4, 0, 1, 1, 2, 3, 200010, 2, [1, 2, -1, -2, -1, -2, 1, 2]]
        self.assertTrue(verify(day, previous, [row], 10, 0))
        row[-1][4] = 1
        self.assertFalse(verify(day, previous, [row], 10, 0))

    def test_exit_uses_closed_price_then_next_open_and_respects_stop(self):
        day = session([0, 50, 70, 53, 49, 55, 50])
        self.assertEqual(execute(day, 1, 2, 20)[4], 5)
        self.assertEqual(execute(day, 1, 1, 20)[4], day.cutoff)
        self.assertEqual(retreat(np.array([-60, -41, -40]), -1, 0, 20), 3)
        day.q.low[3] -= 1200
        self.assertEqual(execute(day, 1, 2, 20)[4], 3)

    def test_no_fallback_and_defense_ignores_early_occupancy(self):
        day = session([0]*10)
        instructions = [[i, [1, 2, -1, -2, 1, 2, -1, -2]] for i in (1, 6)]
        paths, guards = schedules(day, instructions, 20)
        self.assertEqual([t[0] for t in paths["trend_hold"]], [1])
        self.assertEqual([t[0] for t in guards["trend_hold"]], [6])
        for group in schedules(day, [], 20):
            self.assertTrue(all(not seq for seq in group.values()))

    def test_unfillable_open_keeps_the_next_independent_entry(self):
        day = session([0]*10, at=400)
        day.q.op[1] -= 1200
        day.q.low[1] = day.q.op[1]
        rejected = set()
        instructions = [[i, [1, 2, -1, -2, 1, 2, -1, -2]] for i in (1, 6)]
        paths, guards = schedules(day, instructions, 20, rejected)
        self.assertEqual(rejected, {("1", 1)})
        self.assertEqual(paths["trend_hold"][0][0], 6)
        self.assertEqual(guards["trend_hold"][0][0], 6)
        self.assertEqual(paths["fade_hold"][0][0], 1)

    def test_audit_charges_entry_spread_for_long_and_exit_spread_for_short(self):
        day = session([0]*6)
        day.q.stamps[:] = [f"2025-02-03T06:0{i}:00+00:00" for i in range(6)]
        loc = {stamp: i for i, stamp in enumerate(day.q.stamps)}
        day.q.spread[2] = 45
        for side, price, fill, cost in ((1, 200030, 199990, 1200), (-1, 199990, 200055, 1700)):
            audits = dict(friction=0, minimum=10000000, gaps=0, daily=0)
            tr = dict(entry=day.q.stamps[1], exit=day.q.stamps[3], price=price, fill=fill,
                      side=side, ounces=20, stop=200000-side*1000, balance=10000000-cost)
            group = [(dict(fixed=0, full=0), 10000000, tr)]
            self.assertTrue(inspect(day, loc, group, audits))
            self.assertEqual(audits["friction"], cost)
            self.assertEqual(audits["daily"], cost)
            tr["price"] += 1
            self.assertFalse(inspect(day, loc, group, audits))
