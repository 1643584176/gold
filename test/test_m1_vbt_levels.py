import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_vbt_context import group
from strategies.m1_vbt_excursion import excursion
from strategies.m1_vbt_levels import at_entry, levels
from strategies.m1_vbt_replay import choose, classify, check_fills


def sample(values):
    prices = np.array(values+[100])
    q = QuoteBlock([str(i) for i in range(len(prices))], np.full_like(prices, 100),
                   prices+10, prices-10, prices, np.full_like(prices, 20))
    return Day("test", q, np.arange(len(prices)), len(values), "end")


class RangeContextTest(unittest.TestCase):
    def test_first_excursion_needs_a_fill_and_a_realizable_exit(self):
        for sign in (-1, 1):
            day = sample([100, 100+sign*10, 100+sign*80, 100-sign*30])
            self.assertEqual(excursion(prefix(day, 2), sign, 100)["group"], "once")
            day.q.op[3] = 100+sign*80
            event = excursion(prefix(day, 4), sign, 100)
            self.assertEqual((event["group"], event["pnl"]), ("paid", 400))
            day.q.op[3] = 100+sign*60
            self.assertEqual(excursion(prefix(day, 4), sign, 100)["group"], "brief")

    def test_rebreak_and_immediate_return(self):
        day = sample([100, 90, 101, 94])
        self.assertEqual(excursion(prefix(day, 3), -1, 95)["group"], "brief")
        self.assertEqual(excursion(prefix(day, 4), -1, 95)["group"], "again")
        day.times[2:] += 5
        self.assertIsNone(excursion(prefix(day, 4), -1, 95))

    def test_ranges_never_include_the_current_session(self):
        high = np.array([110, 108, 107, 150])
        low = np.array([90, 91, 92, 50])
        ones = np.ones_like(high)
        for n, upper, lower in ((1, 107, 92), (3, 110, 90)):
            top, bottom, edge, side = levels(high, low, 100*ones, 112*ones, 98*ones, 109*ones, ones, n)
            self.assertEqual((top[-1], bottom[-1]), (upper, lower))
            self.assertEqual((edge[-1], side[-1]), (1, 1 if n == 1 else -1))

    def test_close_only_and_both_directions(self):
        for sign in (1, -1):
            day = sample([100, 100+6*sign, 100+5*sign, 100+4*sign, 100-6*sign])
            for k, state in enumerate(("untouched", "held", "touch", "back", "both"), 1):
                edge, side, phase = classify(prefix(day, k), 105, 95)
                self.assertEqual(phase, state)
                self.assertEqual(side, sign if k == 2 else -sign if k == 4 else 0)
                self.assertEqual(edge, sign if 2 <= k <= 4 else 0)

    def test_skip_open_gaps_and_pre_signal_holes(self):
        day = sample([100, 90, 98])
        day.q.op[0] = 94
        self.assertEqual(classify(prefix(day, 3), 105, 95), (0, 0, "outside_open"))
        day.q.op[0] = 100
        day.times[1:] += 2
        self.assertEqual(classify(prefix(day, 3), 105, 95), (0, 0, "gap"))

    def test_farthest_breached_level_wins_once(self):
        states = {1: (-1, -1, "held"), 3: (-1, 1, "back"), 5: (0, 0, "untouched")}
        actions, chosen = choose(states, -1)
        self.assertEqual(chosen, 3)
        self.assertEqual(actions, dict(base=-1, d1=-1, d3=1, d5=-1, outer=1, held=-1, back=1, skip=0))
        states[5] = (-1, 0, "touch")
        actions, chosen = choose(states, -1)
        self.assertEqual(chosen, 5)
        self.assertEqual((actions["outer"], actions["skip"]), (-1, -1))

    def test_frame_not_closed_until_its_end_time(self):
        stamp = datetime(2026, 1, 5, 8, tzinfo=timezone.utc)
        frame = ([stamp-timedelta(hours=4), stamp], [-1, 1])
        self.assertEqual(at_entry(frame, stamp-timedelta(minutes=1))[1], -1)
        self.assertEqual(at_entry(frame, stamp)[1], 1)
        self.assertEqual(at_entry(frame, stamp-timedelta(hours=5)), [None, 0])

    def test_higher_timeframes_can_disagree_or_tie(self):
        context = {"H1": [None, -1], "H4": [None, 1], "D1": [None, 0]}
        self.assertIsNone(group(context, 1))
        context["D1"][1] = 1
        self.assertEqual(group(context, 1), "aligned")
        self.assertEqual(group(context, -1), "opposed")

    def test_execution_checks_guard_against_fallback_and_wrong_direction(self):
        stamp = "2024-01-02T08:01:00+00:00"
        event = dict(actions=dict(base=1, outer=-1, skip=0), reverse=[[stamp, "", -1, 0, 0, 105]])
        trade = dict(entry=stamp, side=1, stop=105, ounces=20, pnl=-100)
        self.assertIsNone(check_fills({"skip": [trade]}, {stamp[:10]: event}))
        self.assertIsNone(check_fills({"outer": [trade]}, {stamp[:10]: event}))
        trade["side"] = -1
        self.assertEqual(check_fills({"outer": [trade]}, {stamp[:10]: event})["outer"]["regular"], 1)
        other = dict(actions=dict(base=1, aligned=-1), reverse=event["reverse"])
        self.assertEqual(check_fills({"aligned": [trade]}, {stamp[:10]: other})["aligned"]["regular"], 1)
