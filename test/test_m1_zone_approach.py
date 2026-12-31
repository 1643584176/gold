import unittest

from strategies.m1_approach_review import rebuild, split_pairs
from strategies.m1_market import prefix
from strategies.m1_prior_excursion import scan
from strategies.m1_zone_approach import approach, collect, decisions, matched, path_result
from test_m1_intraday_wave import day_with


def shape(values, side=1):
    day = day_with([x*side for x in values])
    return approach(day, len(values), 319900, 320100, side)


class ZoneApproachTest(unittest.TestCase):
    def test_mirror_the_same_three_paths(self):
        for sign in (1, -1):
            for marks, kind, turns in (([-20, 30, 50], "cross", 1),
                                       ([15, -25, 10], "weave", 2),
                                       ([90, 20, 60], "edge", 0)):
                r = shape([*marks, 120], sign)
                self.assertEqual((r["state"], r["turns"], r["inside"]), (kind, turns, 3))

    def test_boundary_tick_and_exact_middle_are_not_a_free_cross(self):
        self.assertEqual(shape([-39, 0, 10, 100])["state"], "middle")
        self.assertEqual(shape([-10, -20, 100])["state"], "jump")
        self.assertEqual(shape([0, 105])["state"], "single")
        self.assertEqual(shape([50, -11, 110])["turns"], 2)
        self.assertEqual(shape([35, 100])["excess"], 0)
        self.assertEqual(shape([35, 101], -1)["excess"], 0)
        self.assertIsNone(shape([35, 100], -1))
        self.assertIsNone(shape([100, 110]))

    def test_only_last_contiguous_inside_run_counts(self):
        values = [-10, 120, 40, -10, 20, 110]
        self.assertEqual(shape(values)["begin"], 2)
        day = day_with(values)
        day.times[4:] += 1
        observed = approach(day, 6, 319900, 320100, 1)
        self.assertEqual((observed["begin"], observed["state"]), (4, "single"))
        day.times[5:] += 1
        self.assertIsNone(approach(day, 6, 319900, 320100, 1))

    def test_current_trade_open_and_later_bars_do_not_modify_approach(self):
        day = day_with([-20, 50, 100, -250, -20])
        args = (3, 319900, 320100, 1)
        expected = approach(prefix(day, 3), *args)
        day.q.close[3:] = 0
        day.q.op[3] = 329000
        self.assertEqual(approach(day, *args), expected)

    def test_immediate_switch_is_never_rearmed_and_others_wait(self):
        info = dict(state="weave")
        before = decisions(info, 4, False)
        self.assertEqual(before, dict(first=4, weave=4))
        after = decisions(info, 4, False, 8)
        self.assertEqual(after["weave"], 4)
        self.assertEqual(after["avoid"], 8)
        self.assertEqual(after["cross"], 8)
        self.assertEqual(after["edge"], 8)
        fresh = decisions(dict(state="edge"), 4, True, 8)
        self.assertEqual(fresh["fresh_avoid"], 4)
        self.assertEqual(fresh["fresh_weave"], 8)

    def test_forward_observation_stops_before_return_or_gap(self):
        day = day_with([100, 299, 0, 800])
        r = dict(first=1, side=1, pullback=3, end="return")
        self.assertEqual(path_result(day, r, 200), "return")
        day.q.close[1] += 1
        self.assertEqual(path_result(day, r, 200), "advanced")
        day.times[2:] += 10
        self.assertEqual(path_result(day, dict(first=1, side=1, end="gap"), 200), "gap")

    def test_common_cells_exclude_unmatched_year_direction_or_fresh_state(self):
        def record(kind, status="return", side=1, fresh=False):
            return dict(state=kind, outcome=status, side=side, fresh=fresh, width=520, excess=5)
        rows = {"2025a": record("cross"), "2025b": record("edge"),
                "2025c": record("weave", "advanced"), "2025d": record("weave"),
                "2026e": record("edge"), "2025f": record("edge", "advanced", -1),
                "2025g": record("edge", "advanced", fresh=True)}
        result = matched(rows)
        self.assertEqual(set(result), {"all", "later", "2025"})
        self.assertEqual(result["all"]["weight"], 1)
        self.assertEqual(result["all"]["totals"]["weave"]["advanced"], .5)
        self.assertEqual(result["all"]["totals"]["edge"]["advanced"], 0)

    def test_rebuilt_orders_preserve_all_entries_and_reject_changed_history(self):
        day = day_with([0, 0, 400, 1300, 0, 700, 0], n=9)
        rows = {day.q.stamps[r["first"]]: r for r in scan(day)}
        events = collect(day, rows, verify=True)
        self.assertEqual(len(rebuild(day, events)["first"]), 2)
        next(iter(events.values()))["width"] += 1
        self.assertIsNone(rebuild(day, events))

    def test_identical_opens_have_no_timing_gain(self):
        pairs = dict(matched={"a": dict(delta=50, entry=0, exit=50),
                              "b": dict(delta=140, entry=90, exit=50)},
                     missed={"c": 400}, new={"d": -10})
        result = split_pairs(pairs, {"a": dict(open="a"), "b": dict(open="later")})
        self.assertEqual(result, dict(identical=1, different_exit={"a": 50},
                                      delayed=1, entry=90, exit=50, missed=400, new=-10))


if __name__ == "__main__":
    unittest.main()
