import unittest

import numpy as np

from strategies.m1_execution import order
from strategies.m1_market import Day, QuoteBlock
from strategies.m1_two_levels import breakpoints, observe, outcomes, phases, retest, trace
from strategies.m1_two_levels_replay import alternatives, select
from strategies.m1_two_levels_review import band_context, decompose, freeze


def sample(values, side=1):
    c = 200000+side*np.array([100]*22+list(values)+[100])
    stamps = [f"2022-11-14T07:{i:02}:00+00:00" for i in range(len(c))]
    q = QuoteBlock(stamps, c.copy(), c+5, c-5, c, np.full(len(c), 20))
    day = Day("2022-11-14", q, np.arange(len(c))+420, len(c)-1, stamps[-1])
    row = dict(start=0, bar=21, close=int(c[21]), stamp=stamps[21], bottom=200000,
               old=200000+side*200, width=350, drop=200, side=side, unit=110,
               room=100, kind="larger_lower")
    return day, row


class TwoLevelsTest(unittest.TestCase):
    def test_touch_alone_never_decides_direction(self):
        self.assertEqual(trace([-10, -5, 0, -50], 100)["recovery"], "touch_only")
        self.assertEqual(trace([-10, -5, -50], 100)["recovery"], "absent")
        self.assertEqual(trace([-10, 100], 100)["recovery"], "at_upper")
        self.assertEqual(trace([-10, 110], 100)["recovery"], "direct")
        p = trace([-10, -30, 0, 20, 100, 0, 99], 100)
        self.assertEqual((p["back"], p["deepest"], p["upper_touch"], p["lower_touch"]), (3, 30, 4, 5))
        self.assertEqual(p["race"], "unfinished")

    def test_first_failure_is_not_relabelled_by_later_reclaim(self):
        p = trace([-24, 19, 88, -7, 19, 91, 97, 63], 88)
        self.assertEqual((p["upper_touch"], p["exit"], p["later"]), (2, 3, 5))
        self.assertEqual((p["race"], p["test"]["result"], p["test"]["decision"]), ("lower", "failed", 4))
        self.assertEqual((p["later_test"]["result"], p["later_test"]["decision"]), ("failed", 7))

    def test_retest_requires_a_pull_and_strict_new_extreme(self):
        self.assertEqual(retest([102, 110, 110], 100, 0, 1)["result"], "no_pull")
        self.assertEqual(retest([102, 110, 100, 110], 100, 0, 1)["result"], "open")
        p = retest([102, 110, 100, 110, 111], 100, 0, 1)
        self.assertEqual((p["touch"], p["pull"], p["decision"]), (2, 2, 4))
        self.assertEqual(retest([-10, -20, -5, -21], 0, 0, -1)["result"], "extended")

    def test_same_break_keeps_latest_already_confirmed_setup(self):
        day, r = sample([-30, 10, -2])
        old = dict(r, bar=20, stamp=day.q.stamps[20])
        edge = dict(result="low", stamp=day.q.stamps[22])
        selected, skipped = breakpoints(day, [old, r], {v["stamp"]: {"edge": edge} for v in [old, r]})
        self.assertEqual(skipped, [old["stamp"]])
        self.assertEqual(selected[22][0]["stamp"], r["stamp"])

    def test_mirror_prefix_and_equal_move_start_after_decision(self):
        records = []
        for s in (1, -1):
            day, setup = sample([-10, 20, -6, -60, -5, -75, 35], s)
            rec = observe(day, 22, day.cutoff, setup, [])
            same = observe(day, 22, day.cutoff-1, setup, [])
            self.assertEqual(rec["phases"], same["phases"])
            self.assertEqual(phases(rec["path"])["decision"], 5)
            self.assertEqual(outcomes(day, 22, day.cutoff, rec)["decision"]["result"], "up")
            self.assertEqual(outcomes(day, 22, day.cutoff-1, same)["decision"]["result"], "gap")
            self.assertEqual(select([rec])[0][0][2], -s)
            records.append(rec)
        self.assertEqual(select(records)[1]["opposed"], 2)
        self.assertFalse(freeze(records))

    def test_signal_cannot_trade_without_a_resolved_inside_return(self):
        for values in ([-10, 210, 205, 230], [-10, 200, 210, 205, 230], [-10, 50, 205, 201]):
            day, setup = sample(values)
            self.assertFalse(select([observe(day, 22, day.cutoff, setup, [])])[0])

    def test_original_signal_priority_and_no_fill_on_empty_branch(self):
        day, _ = sample([-10, 50, 205, 201, 220])
        base = (order(day, 21, 1),)
        paths, tags, primary, _ = alternatives(day, base, [])
        self.assertTrue(all(seq == base for seq in paths.values()))
        self.assertEqual(primary["both"], base)
        self.assertFalse(tags["upper"])

    def test_return_to_the_mean_can_be_below_the_break(self):
        rec = dict(side=1, bottom=102, phases={"break": dict(price=100, mean20=2200)},
                   middle=dict(price=95, mean20=1880))
        change = decompose(rec)
        self.assertEqual((change["price20"], change["line20"], change["gap20"]), (-100, 320, 200))
        self.assertFalse(change["recovered"])
        self.assertFalse(change["frozen"])

    def test_band_crosses_are_distinct_and_reset_at_the_mean(self):
        for v, expected in ((80, "repeat"), (150, "first")):
            day, _ = sample([10, v, -90])
            rec = dict(source=day.q.stamps[22], side=1, phases={"break": {"stamp": day.q.stamps[24]}})
            self.assertEqual(band_context(day, [rec])[rec["source"]]["label"], expected)
