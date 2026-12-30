import unittest
from datetime import date, timedelta

import numpy as np

from strategies.m1_cost_turns import signals, turns, verify
from strategies.m1_execution import diagnostic, order
from strategies.m1_level_revisit import Level, known_levels, observe, response
from strategies.m1_lot_size import SizeBook
from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_revisit_exit import exits
from strategies.m1_revisit_probes import rebounds
from strategies.m1_revisit_replay import build, merge
from strategies.m1_revisit_review import conflicts
from strategies.m1_revisit_second import candidate, exit_bar
from strategies.m1_same_level_paths import approach, reveal
from strategies.m1_week_paths import outside, walk
from strategies.m1_window_ceiling import rolling


def quotes(values, offset=0):
    d = (date(2024, 1, 1)+timedelta(days=offset)).isoformat()
    t = np.arange(420, 420+len(values))
    stamps = [f"{d}T07:{j:02}:00+00:00" for j in range(len(t))]
    close = np.array(values)+200000
    q = QuoteBlock(stamps, close.copy(), close+5, close-5, close, np.full(len(t), 20))
    return Day(d, q, t, len(t)-1, stamps[-1])


def support():
    return Level("2023-12-29", "p", "confirmed", 1, 200000, 100)


class CostTurnTest(unittest.TestCase):
    def test_fees_strict_cross_and_alternating_spread(self):
        prices = [0, 60, 61, 100, 39, 30, 0, 61]
        self.assertEqual(list(turns(prices, [20]*8)), [(2, 1), (4, -1), (7, 1)])
        self.assertEqual(list(turns(prices, [20]*4+[40]*4)), [(2, 1), (6, -1)])

    def test_gap_restarts_and_liquidation_cannot_be_an_entry(self):
        day = quotes([0, 100, 200, 100, 250, 0, 200])
        day.times[2:] += 4
        self.assertEqual(signals(day), {3: -1, 4: 1})
        self.assertTrue(verify(day, signals(day)))
        self.assertFalse(verify(day, {3: 1, 4: 1}))


class SameLevelTest(unittest.TestCase):
    def test_match_uses_only_approach_and_first_breaching_close(self):
        day = quotes([160, 130, 50, -10, 20, -300, 200])
        obs = approach(day, 200000, 100)
        self.assertEqual(obs["path"], [200130, 200050, 199990])
        self.assertEqual(obs, approach(prefix(day, 4), 200000, 100))
        self.assertEqual(reveal(day, obs, 200000, 100)["reason"], "lower")
        day.q.close[5] = 200300
        self.assertEqual(obs, approach(day, 200000, 100))
        self.assertEqual(reveal(day, obs, 200000, 100)["reason"], "upper")
        day.times[5:] += 3
        self.assertEqual(reveal(day, obs, 200000, 100)["reason"], "gap")

    def test_no_substituting_a_later_descent_or_bridging_a_gap(self):
        self.assertIsNone(approach(quotes([10, -10, 150, -10, 30]), 200000, 100))
        day = quotes([150, 80, -10, 100])
        day.times[2:] += 1
        self.assertIsNone(approach(day, 200000, 100))


class RevisitTest(unittest.TestCase):
    def test_breakout_requires_confirmed_pivot_and_remaining_intact(self):
        day = quotes([0, 100, 0, 150, 200, 180, 160])
        lines = known_levels(day, 100)
        self.assertEqual([(r.price, r.side) for r in lines], [(200100, 1)])
        self.assertEqual(lines[0].established, day.q.stamps[4])
        day.q.close[-1] = 200100
        self.assertEqual(known_levels(day, 100), [])

    def test_reclaim_uses_closed_quotes_and_exit_waits_for_open(self):
        day = quotes([110, -10, -30, 70, 80, -10, -50, 100])
        result = observe(day, support(), 1, signals(day), 100)
        self.assertEqual((result["status"], result["k"]), ("reclaim", 4))
        self.assertEqual(result["orders"][1][1], day.q.stamps[6])
        before = response(day, support(), signals(day))
        view = prefix(day, 4)
        self.assertEqual(response(view, support(), signals(view)), before)
        day.q.close[4:] += 500
        self.assertEqual(response(day, support(), signals(day)), before)

    def test_extending_after_an_open_through_and_gap_censoring(self):
        day = quotes([-30, -110, -100, -200, -300])
        r = response(day, support(), signals(day))
        self.assertEqual((r["status"], r["opened_through"], r["direction"]), ("extend", True, -1))
        day.times[1:] += 3
        self.assertEqual(response(day, support(), signals(day))["status"], "gap")

    def test_stop_in_entry_minute_is_not_dropped_or_cut_at_the_open(self):
        day = quotes([-30, -110, -100, -200, -300])
        day.q.high[2] += 1500
        r = observe(day, support(), 2, signals(day), 100)
        self.assertFalse(r["invalidated"])
        self.assertEqual(r["orders"][1][0], r["orders"][1][1])
        self.assertLess(r["guard"], 0)
        base = (order(day, 3, 1),)
        paths, tags, _, _ = build(day, base, [r])
        self.assertEqual(paths["guard"][0][4], 2)
        self.assertEqual(tags["guard"], {day.q.stamps[2]: 0})

    def test_original_wins_tie_and_skipped_parent_cancels_retries(self):
        day = quotes([0]*10)
        main, retry = (2, 1, 0, 0, 4), (6, 1, 0, 0, 8)
        new = (1, -1, 0, 0, 3)
        seq, tags = merge(day, (main, retry), [(3, new)])
        self.assertEqual((seq, tags), ((new,), {day.q.stamps[1]: 3}))
        self.assertEqual(merge(day, (main, retry), [(0, main)]), ((main, retry), {}))
        day.times[1] = 200
        self.assertEqual(merge(day, (new, retry), [(0, (1, 1, 0, 0, 4))])[0], (new, retry))

    def test_standalone_never_inherits_a_base_trade(self):
        days = [quotes([0]*6, i) for i in (0, 5, 13, 14)]
        records = [(d, {"base": [list(x) for x in diagnostic(d, (order(d, 1, 1),))]}) for d in days]
        paths = rolling(records, modes=("solo",), planner=lambda d, b, info, m: build(d, b, [])[0],
                        regular_plan=lambda *args: {"solo": ()}, book_factory=lambda now, m: SizeBook(now, 20))
        self.assertEqual(paths["solo"][0][2:4], ("failed_timeout", 0))
        self.assertEqual(paths["solo"][0][7], 0)

    def test_week_open_and_later_steps_are_separate(self):
        day = quotes([0, 110, 0, -125, -230, -215])
        result = walk(day, 100, 200000)
        self.assertEqual((result["opening"], result["back"], result["away"]), ("reverse", 1, 1))
        self.assertEqual(result["last_back"], 0)
        self.assertEqual(outside(day, (199800, 199950), 100), "extend")
        day.times[2:] += 7
        self.assertEqual(walk(day, 100, 200000)["opening"], "gap")

    def test_second_bounce_requires_unbroken_excursion_and_mirrors(self):
        for side in (1, -1):
            pattern = [100, -10, -200, -130, -110, -300, -195, -100, 20]
            day = quotes([side*x for x in pattern])
            row = dict(side=side, price=200000, probe=1)
            pair = rebounds(day, row, signals(day))
            self.assertEqual([t["trough"] for t in pair], [-200, -300])
            self.assertEqual(pair[1]["rebound"], -195)
            day.q.close[4] = 200000
            self.assertEqual(rebounds(day, row, signals(day)), pair[:1])
            day.q.close[4] -= 110*side
            day.times[5:] += 2
            self.assertEqual(rebounds(day, row, signals(day)), pair[:1])

    def test_missing_retry_is_not_counted_as_directly_blocked(self):
        original = [dict(entry="2020-01-02T07:0"+str(i), pnl=100*i) for i in (1, 3, 5)]
        modified = [original[0], dict(entry="2020-01-02T07:02", exit="2020-01-02T07:03", event=0)]
        self.assertEqual(conflicts(original, modified), dict(missing=2, blocked=1, original_pnl=300))

    def test_second_low_order_is_decided_before_future_path(self):
        day = quotes([100, -10, -200, -130, -90, -170, -100, -80, -190, 10, 20])
        line = dict(side=1, price=200000, probe=1, scale=100, age=2)
        row = dict(event=0, bar=6, outcome="further")
        plan = candidate(day, line, row)
        self.assertEqual(plan["k"], 7)
        self.assertEqual(plan["orders"][1][1], day.q.stamps[9])
        self.assertIsNone(exit_bar(day, 7, 100, 8))
        day.q.close[8] += 300
        self.assertEqual(candidate(day, line, row)["k"], 7)
        day.q.close[5] = 199790
        self.assertIsNone(candidate(day, line, row))

    def test_opposing_bounce_only_exits_live_parent_and_leaves_defense_intact(self):
        day = quotes([0]*10)
        day.q.low[5] -= 1200
        base = (order(day, 1, 1), order(day, 6, 1))
        events = [dict(k=1, direction=-1), dict(k=2, direction=1), dict(k=3, direction=-1)]
        audit = {}
        plans, _, regular, _ = exits(day, base, events, audit)
        self.assertEqual([t[4] for t in plans["exit"]], [3])
        self.assertEqual(regular["exit"][0][4], 5)
        self.assertEqual(audit[day.q.stamps[1]]["exit"], day.q.stamps[3])
        day.times[1] = 300
        plans, _, _, _ = exits(day, base, events, {})
        self.assertEqual([t[4] for t in plans["exit"]], [3, 9])
